#!/usr/bin/env python3
"""
SIGIL Kiwi Proxy v3.0
=====================
Connects to a public KiwiSDR node, tunes to a frequency,
re-serves audio locally, and runs live signal decoders:

  - Morse tone detector (on/off timing -> dots/dashes -> text)
  - DTMF detector (FFT -> 16-tone matrix -> digit)
  - Voice-to-numbers (Web Speech API via browser, triggered here)

Usage:
    python kiwi_proxy.py --freq 4625 --host 44.31.191.63:8073 --ws-port 9000 --http-port 9001

Find nodes at: http://rx.kiwisdr.com
"""

import asyncio
import websockets
import websocket
import struct
import argparse
import threading
import json
import time
import math
import logging
import collections
from http.server import HTTPServer, BaseHTTPRequestHandler

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger('kiwi_proxy')

PUBLIC_NODES = [
    "44.31.191.63:8073",           # EI5IN — Ireland (Mullingar, good HF)
    "f5nkp.freeboxos.fr:8073",     # F5NKP — France (Paris)
    "sdr.w4ax.com:8073",           # W4AX — USA East Coast
    "kiwisdr.sk3w.se:8073",        # SK3W — Sweden
    "hb9rlm.ddns.net:8073",        # HB9RLM — Switzerland
    "dl8las.proxy.kiwisdr.com:8073", # DL8LAS — Germany
    "db0hal.dyndns.org:8073",      # DB0HAL — Germany (Halle)
    "daviken.ddns.net:8073",       # Chantilly, France
    "80.181.118.78:8073",          # IZ0INA — Rome, Italy
]

SAMPLE_RATE = 12000  # KiwiSDR native audio rate

# ---------------------------------------------------------------------------
# MORSE DECODER
# ---------------------------------------------------------------------------
MORSE_TABLE = {
    '.-':'A','-...':'B','-.-.':'C','-..':'D','.':'E','..-.':'F',
    '--.':'G','....':'H','..':'I','.---':'J','-.-':'K','.-..':'L',
    '--':'M','-.':'N','---':'O','.--.':'P','--.-':'Q','.-.':'R',
    '...':'S','-':'T','..-':'U','...-':'V','.--':'W','-..-':'X',
    '-.--':'Y','--..':'Z','-----':'0','.----':'1','..---':'2',
    '...--':'3','....-':'4','.....':'5','-....':'6','--...':'7',
    '---..':'8','----.':'9','.-.-.-':'.','--..--':',','..--..':'?',
    '-...-':'=','-..-.':'/','.--.-.':'@',
}

class MorseDecoder:
    """
    CW/Morse decoder with automatic speed calibration.
    Measures actual tone durations from signal to derive dot length,
    then calibrates dash/gap thresholds automatically.
    Reports WPM estimate.
    """
    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sr = sample_rate
        self.chunk_ms = 10
        self.chunk_size = int(sample_rate * self.chunk_ms / 1000)
        self.buffer = []
        self.state = False
        self.state_duration = 0
        self.symbols = []
        self.decoded = []

        # Timing — starts at 20 WPM (60ms dot), auto-calibrates
        self.dot_len = 6
        self.dash_len = 18
        self.char_gap = 18
        self.word_gap = 42
        self.min_tone_chunks = 2

        # Auto-calibration
        self.tone_durations = collections.deque(maxlen=50)
        self.calibrated = False
        self.wpm = 20

        # Energy threshold
        self.energy_history = collections.deque(maxlen=200)
        self.threshold = 800

    def feed(self, samples):
        self.buffer.extend(samples)
        results = []
        while len(self.buffer) >= self.chunk_size:
            chunk = self.buffer[:self.chunk_size]
            self.buffer = self.buffer[self.chunk_size:]
            result = self._process_chunk(chunk)
            if result:
                results.append(result)
        return results

    def _rms(self, samples):
        if not samples: return 0
        return math.sqrt(sum(s*s for s in samples) / len(samples))

    def _process_chunk(self, chunk):
        energy = self._rms(chunk)
        self.energy_history.append(energy)
        if len(self.energy_history) > 50:
            mean = sum(self.energy_history) / len(self.energy_history)
            variance = sum((e-mean)**2 for e in self.energy_history) / len(self.energy_history)
            stddev = math.sqrt(variance)
            self.threshold = mean + 2.5 * stddev
            self.threshold = max(self.threshold, 800)
        tone_on = energy > self.threshold
        if tone_on == self.state:
            self.state_duration += 1
        else:
            result = self._on_transition(self.state, self.state_duration)
            self.state = tone_on
            self.state_duration = 1
            return result
        return None

    def _calibrate(self):
        if len(self.tone_durations) < 8: return
        sorted_tones = sorted(self.tone_durations)
        n_dots = max(1, len(sorted_tones) // 3)
        dot_candidates = sorted_tones[:n_dots]
        est_dot = sum(dot_candidates) / len(dot_candidates)
        if 1 <= est_dot <= 20:
            self.dot_len = max(1, int(est_dot))
            self.dash_len = self.dot_len * 3
            self.char_gap = self.dot_len * 3
            self.word_gap = self.dot_len * 7
            self.min_tone_chunks = max(1, self.dot_len // 2)
            self.wpm = int(1200 / (self.dot_len * self.chunk_ms))
            self.calibrated = True
            log.debug(f"Morse calibrated: dot={self.dot_len*self.chunk_ms}ms WPM~{self.wpm}")

    def _on_transition(self, was_on, duration):
        if was_on:
            if duration < self.min_tone_chunks: return None
            self.tone_durations.append(duration)
            if len(self.tone_durations) % 5 == 0:
                self._calibrate()
            threshold = self.dot_len * 2.0
            if duration <= threshold:
                self.symbols.append('.')
            elif duration <= self.dash_len * 2.0:
                self.symbols.append('-')
        else:
            if duration >= self.word_gap:
                char = self._decode_symbols()
                self.symbols = []
                if char:
                    self.decoded.append(char)
                    self.decoded.append(' ')
                    return {'type': 'morse_word', 'char': char + ' ', 'wpm': self.wpm}
            elif duration >= self.char_gap:
                char = self._decode_symbols()
                self.symbols = []
                if char:
                    self.decoded.append(char)
                    return {'type': 'morse_char', 'char': char, 'wpm': self.wpm}
        return None

    def _decode_symbols(self):
        if not self.symbols: return None
        code = ''.join(self.symbols)
        return MORSE_TABLE.get(code, f'[{code}]')

    def get_decoded_text(self): return ''.join(self.decoded)
    def get_wpm(self): return self.wpm
    def is_calibrated(self): return self.calibrated

    def reset(self):
        self.buffer = []
        self.symbols = []
        self.decoded = []
        self.state = False
        self.state_duration = 0
        self.tone_durations.clear()
        self.calibrated = False


# ---------------------------------------------------------------------------
# DTMF DETECTOR
# ---------------------------------------------------------------------------
# Standard DTMF frequencies (Hz)
DTMF_ROW_FREQS = [697, 770, 852, 941]
DTMF_COL_FREQS = [1209, 1336, 1477, 1633]
DTMF_MATRIX = [
    ['1','2','3','A'],
    ['4','5','6','B'],
    ['7','8','9','C'],
    ['*','0','#','D'],
]

class DTMFDetector:
    """
    Detects DTMF tones using Goertzel algorithm (efficient single-frequency DFT).
    Much faster than full FFT for detecting specific frequencies.
    """
    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sr = sample_rate
        self.window_size = int(sample_rate * 0.08)  # 80ms window — needs sustained tone
        self.buffer = []
        self.last_digit = None
        self.last_digit_time = 0
        self.decoded = []

    def feed(self, samples):
        self.buffer.extend(samples)
        results = []
        while len(self.buffer) >= self.window_size:
            window = self.buffer[:self.window_size]
            self.buffer = self.buffer[self.window_size:]
            digit = self._detect(window)
            if digit:
                now = time.time()
                # Debounce — same digit within 200ms = still held
                if digit != self.last_digit or (now - self.last_digit_time) > 0.2:
                    self.last_digit = digit
                    self.last_digit_time = now
                    self.decoded.append(digit)
                    results.append({'type': 'dtmf', 'digit': digit})
        return results

    def _goertzel(self, samples, freq):
        """Compute power at a specific frequency using Goertzel algorithm."""
        n = len(samples)
        k = int(0.5 + n * freq / self.sr)
        omega = 2.0 * math.pi * k / n
        coeff = 2.0 * math.cos(omega)
        s_prev = 0.0
        s_prev2 = 0.0
        for sample in samples:
            s = sample + coeff * s_prev - s_prev2
            s_prev2 = s_prev
            s_prev = s
        power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
        return power

    def _detect(self, samples):
        # Compute power at each DTMF frequency
        row_powers = [self._goertzel(samples, f) for f in DTMF_ROW_FREQS]
        col_powers = [self._goertzel(samples, f) for f in DTMF_COL_FREQS]

        # Find dominant row and column
        max_row = max(range(4), key=lambda i: row_powers[i])
        max_col = max(range(4), key=lambda i: col_powers[i])

        # Check if signal is strong enough — very high floor to reject HF noise
        total_power = sum(row_powers) + sum(col_powers)
        if total_power < 1e11:  # 1000x higher than before
            return None

        row_ratio = row_powers[max_row] / (sum(row_powers) + 1e-6)
        col_ratio = col_powers[max_col] / (sum(col_powers) + 1e-6)

        # Both tones must dominate strongly — >60% of their group (was 40%)
        if row_ratio > 0.6 and col_ratio > 0.6:
            return DTMF_MATRIX[max_row][max_col]
        return None

    def get_decoded_text(self):
        return ''.join(self.decoded)


# ---------------------------------------------------------------------------
# SIGNAL ANALYSER (entropy, dominant freq, anomaly detection)
# ---------------------------------------------------------------------------
class SignalAnalyser:
    """
    Runs periodic analysis on the audio stream:
    - Dominant frequency via Goertzel sweep
    - RMS energy tracking
    - Silence / burst detection
    - Simple FSK detection (two dominant tones = RTTY)
    """
    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sr = sample_rate
        self.buffer = []
        self.analysis_window = sample_rate * 2
        self.energy_history = collections.deque(maxlen=60)
        self.last_analysis = 0
        self.mode_history = collections.deque(maxlen=3)
        self.stable_mode = 'UNKNOWN' 

    def feed(self, samples):
        self.buffer.extend(samples)
        events = []
        if len(self.buffer) >= self.analysis_window:
            window = self.buffer[:self.analysis_window]
            self.buffer = self.buffer[self.analysis_window:]
            events = self._analyse(window)
        return events

    def _goertzel(self, samples, freq):
        n = len(samples)
        if n == 0:
            return 0
        k = int(0.5 + n * freq / self.sr)
        omega = 2.0 * math.pi * k / n
        coeff = 2.0 * math.cos(omega)
        s1 = s2 = 0.0
        for s in samples:
            s1, s2 = s + coeff * s1 - s2, s1
        return s2*s2 + s1*s1 - coeff*s1*s2

    def _rms(self, samples):
        if not samples:
            return 0
        return math.sqrt(sum(s*s for s in samples) / len(samples))

    def _analyse(self, samples):
        events = []
        rms = self._rms(samples)
        self.energy_history.append(rms)
        mean_energy = sum(self.energy_history) / len(self.energy_history)

        # Silence detection
        if rms < 100:
            events.append({'type': 'anomaly', 'severity': 'alert',
                          'msg': 'Signal silence — carrier dropped'})
            events.append({'type': 'mode_id', 'mode': 'SILENCE', 'confidence': 100,
                          'rtty_locked': False})
            return events

        # Sweep frequencies 50-3500Hz
        freq_powers = {}
        for freq in range(50, 3500, 25):
            freq_powers[freq] = self._goertzel(samples[:2400], freq)

        sorted_freqs = sorted(freq_powers.items(), key=lambda x: x[1], reverse=True)
        top_freqs = sorted_freqs[:6]
        self._last_top_freqs = top_freqs

        if not top_freqs or top_freqs[0][1] < 1e5:
            return events

        dom_freq = top_freqs[0][0]
        dom_power = top_freqs[0][1]

        # --- MODE IDENTIFICATION ---

        # Count how many frequencies have significant power (>20% of dominant)
        significant_freqs = [(f, p) for f, p in top_freqs if p > dom_power * 0.2]
        n_sig = len(significant_freqs)

        # Compute spectral spread — wide spread = FT8/FT4/PSK, narrow = CW/RTTY
        if len(significant_freqs) >= 2:
            freqs_only = [f for f, p in significant_freqs]
            spectral_spread = max(freqs_only) - min(freqs_only)
        else:
            spectral_spread = 0

        mode = 'UNKNOWN'
        confidence = 0
        rtty_locked = False
        rtty_mark = 0
        rtty_space = 0

        # FT8/FT4 detection: multiple tones spread across 50-3000Hz, wiggly/changing
        # FT8 uses 8 tones across ~50Hz bandwidth, FT4 uses 4 tones
        # Key signature: many frequencies active simultaneously, spread > 500Hz
        if n_sig >= 3 and spectral_spread > 400:
            mode = 'FT8/FT4'
            confidence = min(90, 50 + n_sig * 10)
            events.append({'type': 'anomaly', 'severity': 'info',
                          'msg': f'Likely FT8/FT4 digital mode — {n_sig} active tones spanning {spectral_spread}Hz — use WSJT-X to decode'})

        # RTTY detection: exactly 2 strong tones with 170Hz or 200Hz separation
        elif n_sig == 2 or (n_sig >= 2 and top_freqs[1][1] > dom_power * 0.4):
            f1, p1 = top_freqs[0]
            f2, p2 = top_freqs[1]
            freq_sep = abs(f1 - f2)
            power_ratio = min(p1, p2) / max(p1, p2)

            # RTTY shift is typically 170Hz (narrow) or 200Hz (wide)
            is_rtty_shift = (140 <= freq_sep <= 220) and power_ratio > 0.35

            if is_rtty_shift:
                mode = 'RTTY'
                confidence = int(power_ratio * 90)
                rtty_locked = True
                rtty_mark = max(f1, f2)   # higher freq = mark
                rtty_space = min(f1, f2)  # lower freq = space
                events.append({'type': 'anomaly', 'severity': 'warn',
                              'msg': f'RTTY LOCKED — mark={rtty_mark}Hz space={rtty_space}Hz shift={freq_sep}Hz ratio={power_ratio:.2f}'})
            elif 100 < freq_sep < 500:
                mode = 'FSK'
                confidence = 40
                events.append({'type': 'anomaly', 'severity': 'info',
                              'msg': f'FSK signal — {f1}Hz/{f2}Hz sep={freq_sep}Hz — may be RTTY, PSK31, or other digital'})

        # CW (Morse) detection: single dominant tone, narrow bandwidth
        elif n_sig == 1 or (n_sig == 2 and top_freqs[1][1] < dom_power * 0.25):
            if 300 <= dom_freq <= 1200:
                mode = 'CW'
                confidence = 70
                events.append({'type': 'anomaly', 'severity': 'info',
                              'msg': f'CW/Morse tone detected at {dom_freq}Hz — Morse decoder active'})

        # PSK31 detection: single tone around 1000Hz with sidebands
        if dom_freq > 800 and n_sig >= 2 and spectral_spread < 200:
            mode = 'PSK31'
            confidence = 60
            events.append({'type': 'anomaly', 'severity': 'info',
                          'msg': f'Possible PSK31 at {dom_freq}Hz — use Fldigi to decode'})

        # Mode debounce — only switch if same mode seen 3 times in a row
        self.mode_history.append(mode)
        if len(self.mode_history) == 3 and len(set(self.mode_history)) == 1:
            self.stable_mode = mode
        stable_mode = self.stable_mode if self.stable_mode != 'UNKNOWN' else mode

        events.append({'type': 'freq_analysis',
                      'dominant_hz': dom_freq,
                      'rms': int(rms),
                      'top_freqs': [(f, int(p/1e6)) for f, p in top_freqs[:4]],
                      'mode': stable_mode,
                      'raw_mode': mode,
                      'confidence': confidence,
                      'rtty_locked': rtty_locked,
                      'rtty_mark': rtty_mark,
                      'rtty_space': rtty_space,
                      'spectral_spread': spectral_spread,
                      'n_sig_freqs': n_sig})

        return events

    def _get_last_top_freqs(self):
        """Return the last computed top frequencies for RTTY decoder."""
        return getattr(self, '_last_top_freqs', [])
# ---------------------------------------------------------------------------
BAUDOT_LTRS = {
    0b00000:None, 0b00001:'E', 0b00010:'\n', 0b00011:'A',
    0b00100:' ',  0b00101:'S', 0b00110:'I',  0b00111:'U',
    0b01000:'\r', 0b01001:'D', 0b01010:'R',  0b01011:'J',
    0b01100:'N',  0b01101:'F', 0b01110:'C',  0b01111:'K',
    0b10000:'T',  0b10001:'Z', 0b10010:'L',  0b10011:'W',
    0b10100:'H',  0b10101:'Y', 0b10110:'P',  0b10111:'Q',
    0b11000:'O',  0b11001:'B', 0b11010:'G',  0b11011:'FIGS',
    0b11100:'M',  0b11101:'X', 0b11110:'V',  0b11111:'LTRS',
}
BAUDOT_FIGS = {
    0b00000:None, 0b00001:'3', 0b00010:'\n', 0b00011:'-',
    0b00100:' ',  0b00101:"'", 0b00110:'8',  0b00111:'7',
    0b01000:'\r', 0b01001:'$', 0b01010:'4',  0b01011:'\a',
    0b01100:',',  0b01101:'!', 0b01110:':',  0b01111:'(',
    0b10000:'5',  0b10001:'"', 0b10010:')',  0b10011:'2',
    0b10100:'#',  0b10101:'6', 0b10110:'0',  0b10111:'1',
    0b11000:'9',  0b11001:'?', 0b11010:'&',  0b11011:'FIGS',
    0b11100:'.',  0b11101:'/', 0b11110:';',  0b11111:'LTRS',
}

class RTTYDecoder:
    """
    FSK RTTY decoder — ITA2/Baudot with proper FIGS/LTRS shift tracking.

    Frame format: 1 start bit (SPACE/0) + 5 data bits (LSB first) + 1.5 stop bits (MARK/1)
    Baud rate: 45.45 (default) or 50
    Shift: auto-detected from FSK analysis

    Sync strategy: scan bit stream for valid start+stop frame patterns.
    On valid frame: decode and track FIGS/LTRS mode.
    On bad frame: skip one bit and retry — self-healing sync.
    """
    def __init__(self, sample_rate=SAMPLE_RATE, baud=45.45):
        self.sr = sample_rate
        self.baud = baud
        self.samples_per_bit = int(sample_rate / baud)
        self.buffer = []
        self.bit_buffer = []
        self.in_figs = False
        self.decoded = []
        self.mark_freq = 0
        self.space_freq = 0
        self.consecutive_good = 0  # track sync quality
        self.consecutive_bad = 0

    def set_frequencies(self, mark_hz, space_hz):
        self.mark_freq = int(mark_hz)
        self.space_freq = int(space_hz)
        self.bit_buffer = []
        self.consecutive_good = 0
        self.consecutive_bad = 0
        log.info(f"RTTY: mark={self.mark_freq}Hz space={self.space_freq}Hz baud={self.baud}")

    def _goertzel(self, samples, freq):
        n = len(samples)
        if n == 0 or freq == 0: return 0.0
        k = int(0.5 + n * freq / self.sr)
        omega = 2.0 * math.pi * k / n
        coeff = 2.0 * math.cos(omega)
        s1 = s2 = 0.0
        for s in samples:
            s1, s2 = s + coeff * s1 - s2, s1
        return s2*s2 + s1*s1 - coeff*s1*s2

    def _get_bit(self, samples):
        """Returns 0 (space/start) or 1 (mark/stop). Higher mark power = 1."""
        if not self.mark_freq or not self.space_freq: return None
        mp = self._goertzel(samples, self.mark_freq)
        sp = self._goertzel(samples, self.space_freq)
        # Require meaningful difference to avoid noise flips
        total = mp + sp
        if total < 1e4: return None  # too quiet
        return 1 if mp > sp else 0

    def feed(self, samples):
        if not self.mark_freq: return []
        self.buffer.extend(samples)
        results = []

        # Convert buffer to bits
        while len(self.buffer) >= self.samples_per_bit:
            chunk = self.buffer[:self.samples_per_bit]
            self.buffer = self.buffer[self.samples_per_bit:]
            bit = self._get_bit(chunk)
            if bit is not None:
                self.bit_buffer.append(bit)

        # Cap buffer
        if len(self.bit_buffer) > 300:
            self.bit_buffer = self.bit_buffer[-150:]

        # Decode frames: scan for start(0) + 5 data + stop(1)
        while len(self.bit_buffer) >= 7:
            if self.bit_buffer[0] == 0:  # potential start bit
                stop_bit = self.bit_buffer[6]
                if stop_bit == 1:
                    # Valid frame
                    data = self.bit_buffer[1:6]
                    code = sum(b << i for i, b in enumerate(data))
                    self.bit_buffer = self.bit_buffer[7:]

                    # Consume optional extra stop bit (1.5 stop convention)
                    if self.bit_buffer and self.bit_buffer[0] == 1:
                        self.bit_buffer = self.bit_buffer[1:]

                    self.consecutive_good += 1
                    self.consecutive_bad = 0

                    char = self._decode_char(code)
                    if char:
                        self.decoded.append(char)
                        results.append({'type': 'rtty', 'char': char})
                else:
                    # Bad stop bit — shift by 1 and retry
                    self.bit_buffer = self.bit_buffer[1:]
                    self.consecutive_bad += 1
                    self.consecutive_good = 0
            else:
                # Not a start bit
                self.bit_buffer = self.bit_buffer[1:]

        return results

    def _decode_char(self, code):
        """Decode a 5-bit Baudot code, handling FIGS/LTRS shifts."""
        # Check for shift codes first (same in both tables)
        if code == 0b11011:  # FIGS
            self.in_figs = True
            return None
        if code == 0b11111:  # LTRS
            self.in_figs = False
            return None
        if code == 0b00000:  # NUL
            return None

        table = BAUDOT_FIGS if self.in_figs else BAUDOT_LTRS
        char = table.get(code)

        # Filter control characters we don't want to display
        if char in (None, '\a', '\r', '\0', 'FIGS', 'LTRS'):
            return None
        if char == '\n':
            return ' '  # convert newlines to spaces for display

        return char

    def get_decoded_text(self): return ''.join(self.decoded)
    def get_sync_quality(self): 
        total = self.consecutive_good + self.consecutive_bad
        if total == 0: return 0
        return int(self.consecutive_good / max(total, 1) * 100)

    def reset(self):
        self.buffer = []
        self.bit_buffer = []
        self.decoded = []
        self.in_figs = False
        self.consecutive_good = 0
        self.consecutive_bad = 0


# ---------------------------------------------------------------------------
# KiwiSDR WebSocket client
# ---------------------------------------------------------------------------
class KiwiClient:
    def __init__(self, host, freq_khz=4625, mode="AM", on_audio=None, on_status=None):
        self.host = host
        self.freq_khz = freq_khz
        self.mode = mode.upper()
        self.on_audio = on_audio
        self.on_status = on_status or (lambda msg, ok=True: None)
        self.ws = None
        self.connected = False
        self.running = False

    def connect(self):
        url = f"ws://{self.host}/kiwi/{int(time.time())}/SND"
        log.info(f"Connecting to KiwiSDR: {url}")
        self.on_status(f"Connecting to {self.host}...")
        try:
            self.ws = websocket.WebSocket()
            self.ws.connect(url, timeout=10)
            self.connected = True
            self.running = True
            self.on_status(f"Connected to {self.host}", True)
            log.info("WebSocket connected")
            self._handshake()
            self._recv_loop()
        except Exception as e:
            self.connected = False
            self.on_status(f"Connection failed: {e}", False)
            log.error(f"Connection error: {e}")

    def _send(self, msg):
        if self.ws and self.connected:
            try:
                self.ws.send(msg)
            except Exception as e:
                log.error(f"Send error: {e}")

    def _passband(self, mode):
        return {'AM':(-5000,5000),'USB':(300,2700),'LSB':(-2700,-300),
                'CW':(-500,500),'FM':(-8000,8000)}.get(mode.upper(),(-5000,5000))

    def _handshake(self):
        self._send("SET auth t=kiwi p=")
        time.sleep(0.5)
        self._send("SET compression=0")
        time.sleep(0.2)
        self._send("SET AR OK in=12000 out=44100")
        time.sleep(0.2)
        self._send("SERVER DE CLIENT sigil_proxy")
        time.sleep(0.2)
        low, high = self._passband(self.mode)
        self._send("SET mod=%s low_cut=%d high_cut=%d freq=%.3f" % (
            self.mode.lower(), low, high, self.freq_khz))
        time.sleep(0.3)
        self._send("SET gen=0 mix=-1")
        time.sleep(0.1)
        self._send("SET genattn=0")
        time.sleep(0.1)
        self._send("SET sq=0 param=0")
        time.sleep(0.1)
        self._send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
        time.sleep(0.2)
        self._send("SET send_iq=0")
        log.info(f"Handshake complete — tuned to {self.freq_khz} kHz {self.mode}")
        self.on_status(f"Tuned to {self.freq_khz} kHz {self.mode} — receiving...", True)

    def tune(self, freq_khz, mode=None):
        self.freq_khz = freq_khz
        if mode:
            self.mode = mode.upper()
        low, high = self._passband(self.mode)
        self._send("SET mod=%s low_cut=%d high_cut=%d freq=%.3f" % (
            self.mode.lower(), low, high, self.freq_khz))
        self.on_status(f"Retuned to {self.freq_khz} kHz {self.mode}", True)
        log.info(f"Retuned to {self.freq_khz} kHz")

    def _recv_loop(self):
        while self.running:
            try:
                opcode, data = self.ws.recv_data()
                if opcode == websocket.ABNF.OPCODE_BINARY:
                    self._handle_binary(data)
                elif opcode == websocket.ABNF.OPCODE_TEXT:
                    self._handle_text(data.decode('utf-8') if isinstance(data, bytes) else data)
            except websocket.WebSocketConnectionClosedException:
                self.connected = False
                self.on_status("Connection closed", False)
                break
            except Exception as e:
                if self.running:
                    log.error(f"Recv error: {e}")
                break

    def _handle_binary(self, data):
        if len(data) < 4:
            return
        tag = data[:3]
        if tag == b'W/F':
            return
        if tag != b'SND':
            return
        if len(data) < 9:
            return
        try:
            seq = struct.unpack('>I', data[4:8])[0]
            rssi = struct.unpack('b', data[8:9])[0]
        except struct.error:
            return
        audio = data[9:]
        if len(audio) >= 2 and self.on_audio:
            self.on_audio(audio, seq, rssi)

    def _handle_text(self, text):
        log.info(f"Server: {text[:100]}")

    def disconnect(self):
        self.running = False
        self.connected = False
        if self.ws:
            try:
                self.ws.close()
            except:
                pass


# ---------------------------------------------------------------------------
# Decoder instances
# ---------------------------------------------------------------------------
morse_decoder = MorseDecoder()
dtmf_detector = DTMFDetector()
signal_analyser = SignalAnalyser()
rtty_decoder = RTTYDecoder()

# ---------------------------------------------------------------------------
# WebSocket server
# ---------------------------------------------------------------------------
connected_clients = set()
kiwi_client = None
proxy_status = {"connected": False, "host": "", "freq": 0, "mode": "", "msg": "Idle"}
_loop = None

async def ws_handler(websocket):
    connected_clients.add(websocket)
    log.info(f"Crypto machine connected (total: {len(connected_clients)})")
    await websocket.send(json.dumps({"type": "status", **proxy_status}))
    try:
        async for message in websocket:
            try:
                cmd = json.loads(message)
                handle_client_command(cmd)
            except Exception as e:
                log.error(f"Command error: {e}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)

def handle_client_command(cmd):
    global kiwi_client
    action = cmd.get("action")
    if action == "tune":
        freq = cmd.get("freq", 4625)
        mode = cmd.get("mode", "AM")
        if kiwi_client and kiwi_client.connected:
            kiwi_client.tune(freq, mode)
            proxy_status["freq"] = freq
            proxy_status["mode"] = mode
            # Reset decoders on retune
            morse_decoder.reset()
        else:
            broadcast_status("Not connected", False)
    elif action == "connect":
        host = cmd.get("host", PUBLIC_NODES[0])
        freq = cmd.get("freq", 4625)
        mode = cmd.get("mode", "AM")
        reconnect(host, freq, mode)
    elif action == "disconnect":
        if kiwi_client:
            kiwi_client.disconnect()
        broadcast_status("Disconnected", False)

async def _broadcast_json(data):
    if connected_clients:
        msg = json.dumps(data)
        await asyncio.gather(*[c.send(msg) for c in connected_clients], return_exceptions=True)

def broadcast_status(msg, ok=True):
    proxy_status["msg"] = msg
    proxy_status["connected"] = ok
    if _loop:
        asyncio.run_coroutine_threadsafe(_broadcast_json({"type": "status", **proxy_status}), _loop)

def on_audio(audio_bytes, seq, rssi):
    n_samples = len(audio_bytes) // 2
    if n_samples < 1:
        return
    try:
        samples = struct.unpack('<%dh' % n_samples, audio_bytes[:n_samples * 2])
    except struct.error:
        return

    # Send waveform + raw audio to UI
    downsampled = samples[::2]
    payload = {
        "type": "audio",
        "seq": seq,
        "rssi": rssi,
        "samples": list(downsampled[:512]),
        "raw": list(samples[:1024]),  # raw samples for audio playback
        "freq": proxy_status["freq"],
    }
    if _loop:
        asyncio.run_coroutine_threadsafe(_broadcast_json(payload), _loop)

    # Run decoders in background
    threading.Thread(target=_run_decoders, args=(samples,), daemon=True).start()

_current_mode = {'mode': 'UNKNOWN', 'rtty_locked': False, 'confidence': 0}

def _run_decoders(samples):
    """Run all decoders on a batch of samples and broadcast any results."""
    sample_list = list(samples)

    # Signal analysis runs first — determines what mode we're in
    analysis_results = signal_analyser.feed(sample_list)
    for r in analysis_results:
        if r["type"] == "anomaly" and _loop:
            asyncio.run_coroutine_threadsafe(_broadcast_json({
                "type": "anomaly",
                "severity": r.get("severity", "info"),
                "msg": r.get("msg", ""),
            }), _loop)

        elif r["type"] == "freq_analysis":
            mode = r.get("mode", 'UNKNOWN')
            rtty_locked = r.get("rtty_locked", False)
            _current_mode['mode'] = mode
            _current_mode['rtty_locked'] = rtty_locked
            _current_mode['confidence'] = r.get("confidence", 0)

            # Auto-tune RTTY decoder when we get a real lock
            if rtty_locked:
                mark = r.get("rtty_mark", 0)
                space = r.get("rtty_space", 0)
                if mark and space and (rtty_decoder.mark_freq != mark or rtty_decoder.space_freq != space):
                    rtty_decoder.set_frequencies(mark, space)

            if _loop:
                asyncio.run_coroutine_threadsafe(_broadcast_json({
                    "type": "freq_analysis",
                    "dominant_hz": r.get("dominant_hz"),
                    "rms": r.get("rms"),
                    "top_freqs": r.get("top_freqs", []),
                    "mode": mode,
                    "confidence": r.get("confidence", 0),
                    "rtty_locked": rtty_locked,
                    "rtty_mark": r.get("rtty_mark", 0),
                    "rtty_space": r.get("rtty_space", 0),
                    "n_sig_freqs": r.get("n_sig_freqs", 0),
                    "spectral_spread": r.get("spectral_spread", 0),
                }), _loop)

    current_mode = _current_mode['mode']
    rtty_locked = _current_mode['rtty_locked']

    # MORSE — only run when mode looks like CW, not digital/FT8
    if current_mode in ('CW', 'UNKNOWN'):
        morse_results = morse_decoder.feed(sample_list)
        for r in morse_results:
            if _loop:
                asyncio.run_coroutine_threadsafe(_broadcast_json({
                    "type": "decode",
                    "decoder": "morse",
                    "char": r.get("char", ""),
                    "text": morse_decoder.get_decoded_text(),
                    "wpm": morse_decoder.get_wpm(),
                    "calibrated": morse_decoder.is_calibrated(),
                }), _loop)
    elif current_mode in ('FT8/FT4', 'PSK31') and _loop:
        # Tell the UI we detected a mode we can't decode natively
        asyncio.run_coroutine_threadsafe(_broadcast_json({
            "type": "decode",
            "decoder": "morse",
            "char": "",
            "text": "",
            "suppressed": True,
            "reason": f"{current_mode} detected — Morse decoder suppressed. Use WSJT-X or Fldigi to decode this mode.",
        }), _loop)

    # DTMF
    dtmf_results = dtmf_detector.feed(sample_list)
    for r in dtmf_results:
        if _loop:
            asyncio.run_coroutine_threadsafe(_broadcast_json({
                "type": "decode",
                "decoder": "dtmf",
                "digit": r.get("digit", ""),
                "text": dtmf_detector.get_decoded_text(),
            }), _loop)

    # RTTY — only run when we have a real frequency lock
    if rtty_locked and rtty_decoder.mark_freq:
        rtty_results = rtty_decoder.feed(sample_list)
        for r in rtty_results:
            if _loop:
                asyncio.run_coroutine_threadsafe(_broadcast_json({
                    "type": "decode",
                    "decoder": "rtty",
                    "char": r.get("char", ""),
                    "text": rtty_decoder.get_decoded_text(),
                    "sync_quality": rtty_decoder.get_sync_quality(),
                    "locked": True,
                }), _loop)
    elif not rtty_locked and _loop:
        # Tell UI we're not locked
        asyncio.run_coroutine_threadsafe(_broadcast_json({
            "type": "decode",
            "decoder": "rtty",
            "char": "",
            "locked": False,
            "mode": current_mode,
        }), _loop)

def on_kiwi_status(msg, ok=True):
    proxy_status["msg"] = msg
    proxy_status["connected"] = ok
    log.info(f"Kiwi: {msg}")
    if _loop:
        asyncio.run_coroutine_threadsafe(_broadcast_json({"type": "status", **proxy_status}), _loop)

def reconnect(host, freq, mode, auto_retry=True):
    """
    Connect to a KiwiSDR node. If connection fails or drops,
    automatically cycle through all PUBLIC_NODES until one works,
    then stay on it until it drops again.
    """
    global kiwi_client
    if kiwi_client:
        kiwi_client.disconnect()
    proxy_status["freq"] = freq
    proxy_status["mode"] = mode

    # Build node list: requested host first, then all others as fallbacks
    if host in PUBLIC_NODES:
        node_list = [host] + [n for n in PUBLIC_NODES if n != host]
    else:
        node_list = [host] + PUBLIC_NODES

    def connect_loop():
        global kiwi_client
        node_idx = 0
        consecutive_failures = 0

        while True:
            current_host = node_list[node_idx % len(node_list)]
            proxy_status["host"] = current_host
            log.info(f"Trying node {node_idx % len(node_list) + 1}/{len(node_list)}: {current_host}")
            on_kiwi_status(f"Trying node: {current_host}...", False)

            kiwi_client = KiwiClient(
                host=current_host,
                freq_khz=freq,
                mode=mode,
                on_audio=on_audio,
                on_status=on_kiwi_status,
            )
            kiwi_client.connect()  # blocks until disconnected

            if not auto_retry:
                break

            consecutive_failures += 1
            node_idx += 1  # try next node

            # Brief pause before next attempt — longer after cycling all nodes
            if consecutive_failures >= len(node_list):
                wait = 30
                log.info(f"All {len(node_list)} nodes tried — waiting {wait}s before cycling again...")
                on_kiwi_status(f"All nodes tried — retrying in {wait}s...", False)
                consecutive_failures = 0
                node_idx = 0  # start from top again
            else:
                wait = 3
                log.info(f"Node failed — trying next in {wait}s...")
                on_kiwi_status(f"Node failed — switching to next...", False)

            time.sleep(wait)

    threading.Thread(target=connect_loop, daemon=True).start()

# ---------------------------------------------------------------------------
# HTTP status page
# ---------------------------------------------------------------------------
class StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/status':
            body = json.dumps(proxy_status).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/nodes':
            body = json.dumps(PUBLIC_NODES).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(b"<html><body style='background:#0a0f0a;color:#00ff41;font-family:monospace;padding:2rem'>"
                             b"<h1>SIGIL KIWI PROXY v3</h1>"
                             b"<p>Decoders: Morse / DTMF / Signal Analysis</p>"
                             b"<p>WebSocket: ws://localhost:9000</p>"
                             b"<pre id=s>...</pre>"
                             b"<script>setInterval(()=>fetch('/status').then(r=>r.json()).then(d=>document.getElementById('s').textContent=JSON.stringify(d,null,2)),1000)</script>"
                             b"</body></html>")
    def log_message(self, *args):
        pass

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main(args):
    global _loop
    _loop = asyncio.get_event_loop()
    reconnect(args.host, args.freq, args.mode)
    http = HTTPServer(('localhost', args.http_port), StatusHandler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    log.info(f"HTTP: http://localhost:{args.http_port}")
    log.info(f"WebSocket: ws://localhost:{args.ws_port}")
    log.info(f"Frequency: {args.freq} kHz {args.mode}")
    log.info(f"Decoders: Morse + DTMF + Signal Analysis ACTIVE")
    log.info("Press Ctrl+C to stop")
    async with websockets.serve(ws_handler, "localhost", args.ws_port):
        await asyncio.Future()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIGIL KiwiSDR Proxy v3")
    parser.add_argument("--host", default=PUBLIC_NODES[0])
    parser.add_argument("--freq", type=float, default=4625)
    parser.add_argument("--mode", default="AM")
    parser.add_argument("--ws-port", type=int, default=9000)
    parser.add_argument("--http-port", type=int, default=9001)
    parser.add_argument("--baud", type=float, default=45.45,
                        help="RTTY baud rate: 45.45 (default) or 50")
    args = parser.parse_args()

    # Apply baud rate to RTTY decoder
    rtty_decoder.baud = args.baud
    rtty_decoder.samples_per_bit = int(SAMPLE_RATE / args.baud)
    log.info(f"RTTY baud rate: {args.baud}")

    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        log.info("Proxy stopped")
        if kiwi_client:
            kiwi_client.disconnect()
