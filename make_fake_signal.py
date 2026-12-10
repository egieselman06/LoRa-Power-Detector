"""
make_fake_signal.py

This code generates a fake recording so you can text the lora_power_detector code. Use the terminal to 
choose exactly how strong the LoRa signal is and how much noise there is

This file is only needed for testing

How to Run
    py make_fake_signal.py                      # SNR 0 dB, SF7
    py make_fake_signal.py --snr -5             # signal 5 dB BELOW the noise
    py make_fake_signal.py --sf 12 --snr -15    # long chirps, very weak signal
    py make_fake_signal.py --packets 0          # pure noise (false-alarm test)

It saves fake_recording.bin (complex64 format) and prints the TRUE values.
Then run the detector on it with the SAME --sf and --bw:
    python lora_power_detector.py fake_recording.bin --sf 7 --site "fake test"

This needs numpy
"""

import argparse
import numpy as np


# Funtions for converting between linear power and decibels
# (same formulas as in lora_power_detector.py)

def to_db(power_linear):
    """Plain (linear) power -> decibels:  dB = 10 * log10(power)"""
    return 10 * np.log10(power_linear)


def from_db(power_db):
    """Decibels -> plain (linear) power:  power = 10 ^ (dB / 10)"""
    return 10 ** (power_db / 10)


# Build one chirp

def make_transmitted_chirp(spreading_factor, bandwidth, sample_rate, symbol_value=0, direction="up"):
    """
    Build one chirp the way the tower would send it.

    symbol_value = 0  -> a plain chirp (what the preamble is made of)
    symbol_value = k  -> a DATA chirp: it starts higher up the band, and when it
                         reaches the top it wraps around to the bottom.
                         (DecodingLora - RevSpace: when a chirp reaches the end
                          of the band it "wraps around" to the other side.)

    We build it by listing the frequency at every sample, then adding those up
    (cumulative sum) to get the phase -- the same "speed -> distance" idea from
    the reference chirp.
    """
    n_chips = 2 ** spreading_factor               # number of possible symbol values
    duration = n_chips / bandwidth                # T = 2^SF / BW
    n_samples = int(round(duration * sample_rate))
    t = np.arange(n_samples) / sample_rate        # time of each sample

    # Frequency climbs steadily. A bigger symbol_value starts it higher up.
    freq = -bandwidth / 2 + (symbol_value / n_chips) * bandwidth + (bandwidth / duration) * t
    # When it passes the top of the band, wrap it back to the bottom.
    freq = (freq + bandwidth / 2) % bandwidth - bandwidth / 2
    if direction == "down":
        freq = -freq                              # a down-chirp sweeps the other way

    # Add up the frequency over time to get the phase (the arrow's angle).
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate
    return np.exp(1j * phase)                     # length-1 arrow at that angle


# Add noise to build a fake sample

def make_fake_recording(spreading_factor, bandwidth, sample_rate, snr_db,
                        n_packets=3, preamble_length=8, signal_dbfs=-40.0, seed=1):
    """
    Build a fake recording: noise everywhere, with a few LoRa packets dropped
    in at random spots.

    Each packet looks like a real LoRa packet
    (structure from DecodingLora - RevSpace and Reverse Engineering LoRa.pdf):
        - preamble: 8 identical up-chirps
        - sync word: 2 up-chirps with a set shift
        - 2 down-chirps (marks the end of the preamble)
        - 20 data chirps with random values

    snr_db      = signal-to-noise ratio INSIDE the LoRa band
    signal_dbfs = how strong the signal is compared to the SDR's maximum
    """
    rng = np.random.default_rng(seed)      # random numbers (same "seed" = same result each run)
    n_chips = 2 ** spreading_factor

    # HOW STRONG SHOULD THE SIGNAL BE
    signal_power = from_db(signal_dbfs)    # e.g. -40 dBFS -> 0.0001
    amplitude = np.sqrt(signal_power)      # power = amplitude^2, so amplitude = sqrt(power)

    # STRENGTH OF NOISE
    # SNR = signal / noise, so noise (inside the LoRa band) = signal / SNR.
    noise_power_in_band = signal_power / from_db(snr_db)
    # The SDR records a wider band (sample_rate) than LoRa uses (bandwidth).
    # Noise is spread evenly across ALL of it, so the TOTAL noise in the file
    # is bigger by (sample_rate / bandwidth).
    noise_power_total = noise_power_in_band * (sample_rate / bandwidth)

    # BUILD ONE PACKET
    pieces = [make_transmitted_chirp(spreading_factor, bandwidth, sample_rate, 0)
              for _ in range(preamble_length)]                                         # preamble
    pieces += [make_transmitted_chirp(spreading_factor, bandwidth, sample_rate, s)
               for s in (24, 32)]                                                      # sync word
    pieces += [make_transmitted_chirp(spreading_factor, bandwidth, sample_rate, 0, "down")
               for _ in range(2)]                                                      # down-chirps
    pieces += [make_transmitted_chirp(spreading_factor, bandwidth, sample_rate, rng.integers(n_chips))
               for _ in range(20)]                                                     # data
    packet = amplitude * np.concatenate(pieces)

    # Make an empty recording and drop the packets in
    # At least 2 seconds long, longer if the packets are long (high SF).
    length = max(int(2 * sample_rate), 3 * max(n_packets, 1) * len(packet))
    recording = np.zeros(length, dtype=np.complex128)
    if n_packets > 0:
        gap = length // n_packets                      # split the recording into equal slots
        for p in range(n_packets):
            start = p * gap + rng.integers(gap - len(packet))   # random spot inside each slot
            recording[start:start + len(packet)] += packet

    # ADD NOISE EVERYWHERE
    # Random I and Q values. Each gets half the noise power, so I^2 + Q^2
    # averages out to noise_power_total.
    noise = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    noise *= np.sqrt(noise_power_total / 2)
    recording += noise

    truth = {
        "packets": n_packets,
        "signal_dbfs": signal_dbfs,
        "noise_in_band_dbfs": to_db(noise_power_in_band),
        "snr_db": snr_db,
    }
    return recording.astype(np.complex64), truth


# MAIN: READ COMMAND WINDOW AND ACTUALLY BUILD RECORDING/SAMPLE

def main():
    parser = argparse.ArgumentParser(description="Make a fake LoRa recording for testing.")
    parser.add_argument("--sf", type=int, default=7, help="spreading factor (7-12)")
    parser.add_argument("--bw", type=float, default=125e3, help="LoRa bandwidth in Hz")
    parser.add_argument("--sample-rate", type=float, default=1e6, help="samples per second")
    parser.add_argument("--snr", type=float, default=0.0, help="in-band SNR in dB (negative = below the noise)")
    parser.add_argument("--signal-dbfs", type=float, default=-40.0, help="signal strength in dBFS")
    parser.add_argument("--packets", type=int, default=3, help="how many packets (0 = pure noise)")
    parser.add_argument("--seed", type=int, default=1, help="change this to get a different random recording")
    parser.add_argument("--out", default="fake_recording.bin", help="file to save")
    args = parser.parse_args()

    iq, truth = make_fake_recording(args.sf, args.bw, args.sample_rate, args.snr,
                                    n_packets=args.packets, signal_dbfs=args.signal_dbfs,
                                    seed=args.seed)

    # Save as complex64: float I, float Q, float I, float Q, ...
    # (lora_power_detector.py reads this with --format complex64, the default)
    iq.tofile(args.out)

    print(f"Saved {args.out}  ({len(iq) / args.sample_rate:.1f} seconds, complex64)")
    print("TRUE values (compare these to what the detector reports):")
    print(f"  packets        : {truth['packets']}")
    if truth["packets"] > 0:
        print(f"  signal power   : {truth['signal_dbfs']:.1f} dBFS")
        print(f"  in-band SNR    : {truth['snr_db']:.1f} dB")
    print(f"  in-band noise  : {truth['noise_in_band_dbfs']:.1f} dBFS")
    print()
    print("Now run:")
    print(f"  py lora_power_detector.py {args.out} --sf {args.sf} --bw {args.bw:g} "
          f"--sample-rate {args.sample_rate:g} --site \"fake test\"")


if __name__ == "__main__":
    main()
