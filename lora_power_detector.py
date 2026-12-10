"""
lora_power_detector.py

You take a recording with your SDR (RadioHound) somewhere around South Bend.
This program answers two questions about that recording:

    1. Is there a LoRa signal in it?
    2. If yes, how strong is it?

The process

    1. Load the recording (a list I/Q samples)
    2. Keep only the slice of spectrum where LoRa would be located (the 125 kHz band)
    3. Build a reference chirp using parameters
    4. Cut the recording into chirp-length windows. For each window:
              de-chirp it, run an FFT, find the tallest bar (peak_bin)
              and how much the peak is higher than the average (peak_snr)
    5. Decide if LoRa is present: look for several strong windows in a row
              whose peak bar stays in the same place (= a preamble)
    6. Measure the background noise, then measure the power during the
              preamble and subtract the noise (in LINEAR units, not dB)
    7. Print the results and save them to a CSV file (one row per packet)


Some functions are adapted from a GitHub repo found through research:
    chunter18/LoRA-SDR-decode   (files: chirp_detect.py, chirp_monitor.py)

How to Run:
    Try it on a fake recording first (no SDR needed). The fake signal is made
    by a separate file, make_fake_signal.py:
        python make_fake_signal.py --snr 0            (creates fake_recording.bin)
        python lora_power_detector.py fake_recording.bin --site "fake test"

    Run it on a real RadioHound recording:
        python lora_power_detector.py my_recording.bin --format complex64 \
            --sample-rate 1e6 --sf 7 --bw 125e3 --site "North edge"

    Better: also give it a recording made while the tower was OFF,
    so it gets a clean noise measurement:
        python lora_power_detector.py my_recording.bin --noise-file tower_off.bin ...

numpy is needed for this code
"""

import argparse   # reads the options you type on the command line (--sf, --bw, ...)
import csv        # writes the results into a spreadsheet-style .csv file
import os         # checks whether the results file already exists
from datetime import datetime  # puts a timestamp on every result

import numpy as np  # numpy does all the math quickly


# SETTINGS  (change these to match LoRa signal and SDR)

SPREADING_FACTOR = 7        # SF, 7 to 12. Bigger SF = longer chirps = more range
BANDWIDTH_HZ = 125e3        # BW in Hz. US LoRa uses 125, 250 or 500 kHz.
SAMPLE_RATE_HZ = 1e6        # How many I/Q samples per second RadioHound recorded.
CENTER_FREQ_HZ = 915e6      # ISM band LoRa uses

PREAMBLE_LENGTH = 8         # How many identical up-chirps the tower sends first. (8 is standard)
# Calculation for how many windows in a row must agree before identifying it as a preamble
# (preamble length - 2) because the first and last preamble windows often are only partially filled with a chirp
MIN_WINDOWS_IN_A_ROW = PREAMBLE_LENGTH - 2

# How far (in dB) the tallest FFT bar must stick out above the typical bar
# before we call it "strong". Pure noise reads about 0 dB with our SNR formula.
# 5 dB is the default in the GitHub repo's chirp_monitor.py. [FROM: chunter18/LoRA-SDR-decode, chirp_monitor.py, "--threshold" default=5.0]
# Lower = identifies weaker signals but chance of false alarm from noise Higher = reverse
SNR_THRESHOLD_DB = 5.0

# Real transmitters are slightly off-frequency, so the peak can change slightly from window to window. 
# allow the drift "step" to wobble by this many bins.
BIN_STEP_TOLERANCE = 2

# Converts dBFS (relative to the SDR's maximum) into dBm (real-world power).
# Leave as None until you have calibrated your SDR with a known signal.
CALIBRATION_OFFSET_DB = None

# POWER RATING (good / medium / poor)
# Each spreading factor has a lowest SNR a real LoRa radio can still decode.
# These limits come from Semtech's SX1276 datasheet (also listed on
# The Things Network "RSSI and SNR" page and in the survey arXiv 2202.11082).
# Higher SF = can decode further below the noise.
LORA_SNR_LIMIT_DB = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}

# "Margin" = how far the measured SNR is ABOVE that limit.
# 5 dB of margin is the minimum recommended for a reliable link
# 10 dB for "good": double the minimum
GOOD_MARGIN_DB = 10.0     # margin >= 10 dB         -> "good"
MEDIUM_MARGIN_DB = 5.0    # 5 dB <= margin < 10 dB  -> "medium"
                          # margin < 5 dB           -> "poor"


# Functions to convert between linear power and decibels

def to_db(power_linear):
    """
    Turn a plain (linear) power number into decibels.
        dB = 10 * log10(power)
    We use 10 (not 20) because this is POWER, not amplitude.
    """
    # A power of 0 would give log10(0) = minus infinity, so put a tiny floor under it
    return 10 * np.log10(max(power_linear, 1e-30))


def from_db(power_db):
    """
    Turn decibels back into a plain (linear) power number.
        power = 10 ^ (dB / 10)
    You need this before SUBTRACTING powers, because you can't subtract in dB.
    """
    return 10 ** (power_db / 10)


# STEP 1: LOAD THE RECORDING

def load_iq(path, file_format):
    """
    Read a recording file and return it as a numpy list of complex numbers
    (one complex number = one I/Q sample)

    Different SDR tools save files differently, so support three formats:
      - "npy"       : a numpy file saved with np.save()
      - "complex64" : raw file of 32-bit float I, 32-bit float Q, I, Q, ...
                      (GNU Radio ".cfile" files are this format)
      - "int16"     : raw file of 16-bit integer I, Q, I, Q, ...

    >>> CHECK WITH RADIOHOUND: which format does it save?
    """
    if file_format == "npy":
        iq = np.load(path)

    elif file_format == "complex64":
        # numpy can read pairs of floats directly as complex numbers
        iq = np.fromfile(path, dtype=np.complex64)

    elif file_format == "int16":
        raw = np.fromfile(path, dtype=np.int16).astype(np.float32)
        # Divide by 32768 so the biggest possible value becomes 1.0.
        # That way "full scale" = 1, which is what dBFS is measured against.
        raw = raw / 32768.0
        # The numbers alternate I, Q, I, Q ... so take every other one.
        iq = raw[0::2] + 1j * raw[1::2]

    else:
        raise ValueError(f"Unknown file format: {file_format}")

    return iq.astype(np.complex64)


# STEP 2: KEEP ONLY THE LORA BAND

def keep_only_lora_band(iq, sample_rate, bandwidth):
    """
    The SDR records a wide slice of spectrum, but LoRa only uses
    125 kHz. Everything outside that 125 kHz is just extra noise.

    This function:
      1. throws away everything outside the LoRa band
      2. lowers the sample rate to match (fewer samples = faster math)

    Why it matters for us:
      - When the sample rate equals the bandwidth, a window that lands
        halfway between two identical preamble chirps still gives one clean
        FFT spike. (The GitHub repo found that at higher sample rates the spike
        splits in two -- see detection_findings.md, "Window-Chirp Misalignment".)

    Returns: (new_samples, new_sample_rate)
    """
    # [FROM: chunter18/LoRA-SDR-decode, chirp_detect.py, decimate_to_lora()]
    # Adapted: the repo shrinks to 2x the bandwidth; we shrink to 1x the bandwidth, which is what detection_findings.md recommends for preamble detection.

    # How many times smaller the new sample rate is. int() rounds down.
    factor = int(sample_rate / bandwidth)            # [FROM: decimate_to_lora()]
    if factor <= 1:                                  # [FROM: decimate_to_lora()]
        return iq, sample_rate                       # already narrow enough

    # Because of rounding, the new rate may be a little above the bandwidth.
    new_rate = sample_rate / factor                  # [FROM: decimate_to_lora()]

    n = len(iq)                                      # [FROM: decimate_to_lora()]
    n_out = n // factor                              # [FROM: decimate_to_lora()]
    half = n_out // 2                                # [FROM: decimate_to_lora()]

    # go to the frequency view (FFT), keep only the bars near
    # the center (that's the LoRa band), and come back (inverse FFT).
    spectrum = np.fft.fft(iq)                                   # [FROM: decimate_to_lora()]
    kept = np.empty(n_out, dtype=spectrum.dtype)                # [FROM: decimate_to_lora()]
    kept[:half] = spectrum[:half]          # the positive frequencies  [FROM: decimate_to_lora()]
    kept[half:] = spectrum[n - half:]      # the negative frequencies  [FROM: decimate_to_lora()]

    # Back to time samples. Multiplying by (n_out / n) keeps the power the same,
    # so dBFS numbers before and after this step can be compared.
    shrunk = np.fft.ifft(kept) * (n_out / n)                    # [FROM: decimate_to_lora()]

    return shrunk.astype(np.complex64), new_rate


# STEP 3: BUILD THE REFERENCE CHIRP

def make_reference_chirp(spreading_factor, bandwidth, sample_rate, direction="up"):
    """
    Build one perfect, fake LoRa chirp

        T  = 2^SF / BW               how long one chirp lasts
        f0 = -BW/2                   start at the bottom of the band
        k  = BW / T                  how fast the frequency climbs (Hz per second)
        phase(t) = 2*pi * (f0*t + 0.5*k*t^2)   <- "distance" from "speed that rises steadily"
        sample   = e^(j * phase)                <- a point on the circle at that angle

    direction="up"   -> frequency climbs (what the preamble looks like)
    direction="down" -> frequency falls  (what we multiply by to "de-chirp")
    """
    # [FROM: chunter18/LoRA-SDR-decode, chirp_detect.py, generate_chirp()]

    chirp_duration = (2 ** spreading_factor) / bandwidth          # T = 2^SF / BW
    n_samples = int(round(chirp_duration * sample_rate))          # samples in one chirp

    # The time of each sample: 0, 1/fs, 2/fs, ...
    t = np.arange(n_samples, dtype=np.float64) / sample_rate      # [FROM: generate_chirp()]

    f0 = -bandwidth / 2                                           # [FROM: generate_chirp()]
    chirp_rate = bandwidth / chirp_duration                       # [FROM: generate_chirp()]

    if direction == "down":                                       # [FROM: generate_chirp()]
        f0 = bandwidth / 2           # start at the TOP instead   # [FROM: generate_chirp()]
        chirp_rate = -chirp_rate     # and go DOWN                # [FROM: generate_chirp()]

    # phase = "how far around the circle the arrow has gone" at each moment
    phase = 2 * np.pi * (f0 * t + chirp_rate / 2 * t ** 2)        # [FROM: generate_chirp()]

    # e^(j*phase) = cos(phase) + j*sin(phase) = a length-1 arrow pointing at that angle
    return np.exp(1j * phase).astype(np.complex64)                # [FROM: generate_chirp()]


# STEP 4: DE-CHIRP + FFT, ONE WINDOW AT A TIME

def dechirp_and_find_peak(window, down_chirp):
    """
    Take one chirp-length window of the recording and answer:
        peak_bin : WHERE is the tallest FFT bar?
        peak_snr : HOW MUCH does it stick out above average bar? (in dB)

    If a LoRa chirp is in the window, multiplying by the down-chirp makes the FFT shows that 
    tone as one tall bar. If there's only noise, all the bars look the same
    """
    # [FROM: chunter18/LoRA-SDR-decode, chirp_detect.py, dechirp() and dechirp_and_fft()]

    # De-chirp.
    mixed = window * down_chirp                                   # [FROM: dechirp()]

    # np.abs() gives the HEIGHT of each bar (an amplitude, not a power)
    bar_heights = np.abs(np.fft.fft(mixed))                       # [FROM: dechirp_and_fft()]

    # Where is the tallest bar?
    peak_bin = int(np.argmax(bar_heights))                        # [FROM: dechirp_and_fft()]
    peak_height = bar_heights[peak_bin]                           # [FROM: dechirp_and_fft()]

    # The "typical" bar = the MEDIAN. One tall spike barely moves the median,
    # so the median is a good stand-in for the noise level in this window.
    typical_height = np.median(bar_heights)                       # [FROM: dechirp_and_fft()]
    if typical_height <= 0:                                       # [FROM: dechirp_and_fft()]
        return peak_bin, 0.0                                      # (empty window - avoid dividing by 0)

    # 20*log10 (not 10) because bar heights are amplitude, not power
    raw_snr = 20 * np.log10(peak_height / typical_height)         # [FROM: dechirp_and_fft()]

    # even pure noise has some tallest bar. With N bars, that
    # luckiest bar is about 10*log10(log2(N)) dB above the median.
    # Subtracting it makes pure noise read about 0 dB.
    n_bins = len(bar_heights)                                     # [FROM: dechirp_and_fft()]
    noise_baseline = 10 * np.log10(np.log2(n_bins))               # [FROM: dechirp_and_fft()]
    peak_snr = raw_snr - noise_baseline                           # [FROM: dechirp_and_fft()]

    return peak_bin, float(peak_snr)


def scan_recording(iq, down_chirp):
    """
    Slide through the whole recording one chirp-length at a time and run
    dechirp_and_find_peak() on each window.

    Returns four lists (one entry per window):
        starts : which sample the window starts at
        bins   : peak_bin of that window
        snrs   : peak_snr of that window
        powers : average power of that window (linear), used later for noise
    """
    window_len = len(down_chirp)                 # one chirp = one window
    n_windows = len(iq) // window_len            # how many whole windows fit

    starts, bins, snrs, powers = [], [], [], []
    for w in range(n_windows):
        start = w * window_len
        window = iq[start:start + window_len]

        peak_bin, peak_snr = dechirp_and_find_peak(window, down_chirp)

        starts.append(start)
        bins.append(peak_bin)
        snrs.append(peak_snr)
        powers.append(measure_power(window))

    return np.array(starts), np.array(bins), np.array(snrs), np.array(powers)


# STEP 5: IS LORA PRESENT

def bin_step(bin_a, bin_b, n_bins):
    """
    How far did the peak move from one window to the next?

    The FFT bars wrap around like a clock (after the last bar comes bar 0 again),
    so moving from bar 127 to bar 1 is a step of +2, not -126.
    This returns a step between -n_bins/2 and +n_bins/2.
    """
    step = (bin_b - bin_a) % n_bins
    if step >= n_bins / 2:
        step -= n_bins
    return step


def find_preambles(bins, snrs, n_bins):
    """
    Look for a preamble: at least MIN_WINDOWS_IN_A_ROW strong windows in a row
    whose peak stays put (or drifts at a steady rate).

    Why "steady drift" instead of "exactly the same bin"?
      Data chirps jump around randomly, so they break the pattern.
      [IDEA FROM: chunter18/LoRA-SDR-decode, README.md, "Handling Clock Mismatch"
        and detect_preamble_binmatch(): "consistent bin diffs rather than zero bin diffs"]


    Returns a list of detections. Each one says which windows the preamble covered.
    """
    strong = snrs >= SNR_THRESHOLD_DB      # True/False for every window
    detections = []
    i = 0
    n = len(bins)

    while i < n:
        # Skip weak windows
        if not strong[i]:
            i += 1
            continue

        # Window i is strong. See how far a "steady peak" streak goes from here.
        j = i + 1
        first_step = None
        while j < n and strong[j]:
            step = bin_step(bins[j - 1], bins[j], n_bins)
            if first_step is None:
                first_step = step          # the drift rate we expect to continue
            elif abs(step - first_step) > BIN_STEP_TOLERANCE:
                break                      # the peak jumped -> preamble is over
            j += 1

        streak_length = j - i
        if streak_length >= MIN_WINDOWS_IN_A_ROW:
            # Found one! Record it and jump past it so it is not counted twice.
            detections.append({
                "first_window": i,
                "last_window": j - 1,
                "n_windows": streak_length,
                "peak_bin": int(bins[i]),
                "avg_peak_snr_db": float(np.mean(snrs[i:j])),
            })
            i = j
        else:
            i += 1   # not long enough - could be noise

    return detections


# STEP 6: MEASURE POWER

def measure_power(samples):
    """
    Average power of a stretch of samples = average of |x|^2 = average of (I^2 + Q^2).
    |x| is the arrow's length (amplitude); power goes with amplitude squared.
    The result is linear. Use to_db() to see it in dBFS.
    """
    # [FROM: chunter18/LoRA-SDR-decode, chirp_monitor.py, estimate_noise_floor_dbfs()]
    # (the repo does this then immediately converts to dB; this code keeps it linear
    #  so noise can be subtracted later)
    return float(np.mean(np.abs(samples) ** 2))      # [FROM: estimate_noise_floor_dbfs()]


def estimate_noise_from_quiet_windows(powers, snrs, detections, n_windows):
    """
    If a separate noise only file was not uploaded, estimate the noise
    from the recording itself: take all the windows that do not look like LoRa
    and use the meadian of their powers.

    We also skip a few windows after each preamble, because the rest of the
    packet (sync word, data) is still LoRa even when it isn't flagged as strong.
    """
    is_signal = snrs >= SNR_THRESHOLD_DB
    for d in detections:
        # Mark the preamble and a generous chunk after it as "signal".
        # (A packet is often 20-40 chirps long, so we skip 40 windows to be safe.)
        end = min(n_windows, d["last_window"] + 40)
        is_signal[d["first_window"]:end] = True

    quiet_powers = powers[~is_signal]      # "~" means NOT
    if len(quiet_powers) == 0:
        return None                        # no quiet windows at all
    return float(np.median(quiet_powers))


def rate_power(measured_snr_db, spreading_factor):
    """
    Turn the measured SNR into a simple rating: "good", "medium" or "poor".

    We don't rate the raw power (dBFS) because it depends on the SDR's gain.
    Instead we ask: how far above LoRa's decoding limit is this signal?
        margin = measured SNR - SNR limit for this SF

    Returns (rating, margin_db).
    """
    # If the power subtraction failed, the signal was too weak to measure
    # above the noise. With the window lengths we use, that only happens
    # below LoRa's decoding limit, so it counts as "poor".
    if measured_snr_db is None:
        return "poor", None

    margin_db = measured_snr_db - LORA_SNR_LIMIT_DB[spreading_factor]

    if margin_db >= GOOD_MARGIN_DB:
        return "good", margin_db
    elif margin_db >= MEDIUM_MARGIN_DB:
        return "medium", margin_db
    else:
        return "poor", margin_db


def measure_packet_power(iq, starts, window_len, detection, noise_power):
    """
    Work out how strong one detected packet is.

    We measure over the preamble windows only, because:
      - we know exactly where they are
      - LoRa chirps all have the same strength so the preamble's power = the whole packet's power.
    drop the first and last preamble windows because they may be
    only partly filled with chirp.
    """
    first = detection["first_window"]
    last = detection["last_window"]
    if last - first >= 2:
        first += 1
        last -= 1

    start_sample = starts[first]
    end_sample = starts[last] + window_len
    total_power = measure_power(iq[start_sample:end_sample])   # signal + noise, linear

    # subtract to compute signal power (in LINEAR units - never subtract dB values!)
    signal_power = total_power - noise_power

    result = {
        "total_power_dbfs": to_db(total_power),
        "noise_power_dbfs": to_db(noise_power),
    }

    if signal_power > 0:
        result["signal_power_dbfs"] = to_db(signal_power)
        # SNR = signal / noise. In dB that's the difference of two dBFS values.
        result["measured_snr_db"] = to_db(signal_power) - to_db(noise_power)
    else:
        # The signal is buried under the noise: the subtraction can't measure it.
        # The detector still found it (thanks to de-chirping), so trust peak_snr instead.
        result["signal_power_dbfs"] = None
        result["measured_snr_db"] = None

    # Real-world power, only if you've calibrated.
    if CALIBRATION_OFFSET_DB is not None and result["signal_power_dbfs"] is not None:
        result["signal_power_dbm"] = result["signal_power_dbfs"] + CALIBRATION_OFFSET_DB
    else:
        result["signal_power_dbm"] = None

    # Simple interpretation: good / medium / poor
    result["power_rating"], result["snr_margin_db"] = rate_power(
        result["measured_snr_db"], SPREADING_FACTOR)

    return result


# run the calculation steps and return results

def analyze(iq, sample_rate, noise_iq=None):
    """
    Run Steps 2-6 on one recording and return a list of results (one per packet).
    """
    # ---- Step 2: keep only the LoRa band ----
    iq, rate = keep_only_lora_band(iq, sample_rate, BANDWIDTH_HZ)

    # ---- Step 3: build the reference chirp, and its mirror image the down-chirp ----
    up_chirp = make_reference_chirp(SPREADING_FACTOR, BANDWIDTH_HZ, rate, "up")
    # The down-chirp is the complex conjugate (flip every angle) of the up-chirp.
    # [IDEA FROM: Reverse Engineering LoRa.pdf: "Down-chirp is complex conjugate of the up-chirp"]
    down_chirp = np.conj(up_chirp)
    window_len = len(up_chirp)
    n_bins = window_len              # one FFT bar per sample in the window

    # ---- Step 4: scan every window ----
    starts, bins, snrs, powers = scan_recording(iq, down_chirp)

    # ---- Step 5: look for preambles ----
    detections = find_preambles(bins, snrs, n_bins)

    # ---- Step 6a: background noise ----
    if noise_iq is not None:
        # Best option: a separate recording made while the tower was OFF.
        noise_iq, _ = keep_only_lora_band(noise_iq, sample_rate, BANDWIDTH_HZ)
        noise_power = measure_power(noise_iq)
        noise_source = "tower-off file"
    else:
        noise_power = estimate_noise_from_quiet_windows(powers, snrs, detections, len(bins))
        noise_source = "quiet windows"
        if noise_power is None:
            print("WARNING: no quiet windows to measure noise from. Use --noise-file.")
            noise_power = 0.0

    # ---- Step 6b: power of each detected packet ----
    results = []
    for d in detections:
        power_info = measure_packet_power(iq, starts, window_len, d, noise_power)
        results.append({
            "time_in_recording_s": starts[d["first_window"]] / rate,
            "preamble_windows": d["n_windows"],
            "peak_bin": d["peak_bin"],
            "avg_peak_snr_db": d["avg_peak_snr_db"],
            "noise_source": noise_source,
            **power_info,     # adds all the power numbers into this dictionary
        })

    # Also report the overall noise so a "no LoRa found" result still tells you something.
    summary = {
        "windows_scanned": len(bins),
        "noise_power_dbfs": to_db(noise_power) if noise_power > 0 else None,
        "noise_source": noise_source,
        "packets_found": len(results),
    }
    return results, summary


# SAVE FINAL RESULTS

def fmt(value, unit=""):
    """Print a number, or 'n/a' if it's missing."""
    return "n/a" if value is None else f"{value:.1f}{unit}"


def print_results(results, summary, site):
    print()
    print(f"=== Results for site: {site} ===")
    print(f"Windows scanned : {summary['windows_scanned']}")
    print(f"Noise floor     : {fmt(summary['noise_power_dbfs'], ' dBFS')}  (from {summary['noise_source']})")
    print(f"LoRa detected   : {'YES' if results else 'NO'}  ({summary['packets_found']} packet(s))")
    for k, r in enumerate(results, start=1):
        print(f"\n  Packet {k} at {r['time_in_recording_s']:.3f} s into the recording")
        print(f"    preamble windows found : {r['preamble_windows']}")
        print(f"    de-chirp peak SNR      : {r['avg_peak_snr_db']:.1f} dB   (detection strength)")
        print(f"    total power (sig+noise): {fmt(r['total_power_dbfs'], ' dBFS')}")
        print(f"    signal power           : {fmt(r['signal_power_dbfs'], ' dBFS')}")
        print(f"    measured SNR           : {fmt(r['measured_snr_db'], ' dB')}")
        print(f"    POWER RATING           : {r['power_rating'].upper()}"
              f"   ({fmt(r['snr_margin_db'], ' dB')} above the SF{SPREADING_FACTOR} decoding limit"
              f" of {LORA_SNR_LIMIT_DB[SPREADING_FACTOR]} dB)")
        print(f"    signal power (dBm)     : {fmt(r['signal_power_dbm'], ' dBm')}"
              + ("   (not calibrated yet)" if r['signal_power_dbm'] is None else ""))
        if r["signal_power_dbfs"] is None:
            print("    note: signal is below the noise floor, so power subtraction can't")
            print("          measure it. Use the de-chirp peak SNR for this site.")


def save_results_csv(results, summary, site, csv_path):
    """
    Add one row per packet to a CSV file (opens in Excel / Google Sheets).
    If no packet was found, we still add one row saying so, so every site
    you visit shows up in the file.
    """
    columns = ["timestamp", "site", "center_freq_hz", "sf", "bw_hz",
               "lora_detected", "time_in_recording_s", "avg_peak_snr_db",
               "noise_power_dbfs", "total_power_dbfs", "signal_power_dbfs",
               "measured_snr_db", "power_rating", "signal_power_dbm", "noise_source"]

    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()     # column titles, only once

        base = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "site": site,
            "center_freq_hz": CENTER_FREQ_HZ,
            "sf": SPREADING_FACTOR,
            "bw_hz": BANDWIDTH_HZ,
        }
        if not results:
            writer.writerow({**base, "lora_detected": False,
                             "power_rating": "not detected",
                             "noise_power_dbfs": summary["noise_power_dbfs"],
                             "noise_source": summary["noise_source"]})
        for r in results:
            writer.writerow({**base, "lora_detected": True, **r})

    print(f"\nSaved to {csv_path}")


# MAIN

def main():
    global SPREADING_FACTOR, BANDWIDTH_HZ, SAMPLE_RATE_HZ, CALIBRATION_OFFSET_DB

    parser = argparse.ArgumentParser(description="Detect LoRa and measure its power in an SDR recording.")
    parser.add_argument("recording", help="path to the I/Q recording file")
    parser.add_argument("--format", default="complex64", choices=["complex64", "int16", "npy"],
                        help="how the file stores I/Q samples (default: complex64)")
    parser.add_argument("--sample-rate", type=float, default=SAMPLE_RATE_HZ, help="samples per second")
    parser.add_argument("--sf", type=int, default=SPREADING_FACTOR, help="spreading factor (7-12)")
    parser.add_argument("--bw", type=float, default=BANDWIDTH_HZ, help="LoRa bandwidth in Hz")
    parser.add_argument("--noise-file", help="recording made with the tower OFF (best noise measurement)")
    parser.add_argument("--site", default="unnamed site", help="name of where you recorded")
    parser.add_argument("--calibration-offset", type=float, help="dB to add to dBFS to get dBm")
    parser.add_argument("--csv", default="lora_results.csv", help="where to save results")
    args = parser.parse_args()

    # Copy the command-line choices into the settings.
    SPREADING_FACTOR = args.sf
    BANDWIDTH_HZ = args.bw
    SAMPLE_RATE_HZ = args.sample_rate
    if args.calibration_offset is not None:
        CALIBRATION_OFFSET_DB = args.calibration_offset


    iq = load_iq(args.recording, args.format)
    noise_iq = load_iq(args.noise_file, args.format) if args.noise_file else None
    results, summary = analyze(iq, SAMPLE_RATE_HZ, noise_iq)
    print_results(results, summary, args.site)
    save_results_csv(results, summary, args.site, args.csv)


if __name__ == "__main__":
    main()
