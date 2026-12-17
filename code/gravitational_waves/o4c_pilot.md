# O4c recovery pilot 2 — diagnostic only, 16 December 2026

The [original lock](o4c_protocol.md), LF Git blob
`d5af8c5f4ebba99c3d7da5d21007c57f9130a1ca`, rejected **all** eligible
Livingston seconds at the quality cut, before scoring. The injection mask
was 23 rather than 31 throughout: the continuous-wave hardware-injection
bit was clear. See [GWOSC flag meanings](https://gwosc.org/techdetails/).
This is not evidence about a line. The original decision is final.

Before any recovery scores are examined, run two **non-qualifying** pilots:

* V1, the separate Virgo file for the same release, requiring all five
  no-injection flags, DATA and CBC_CAT1. This is a different detector and
  has independent training, calibration and validation noise.
* L1, exclusively the windows **excluded** by protocol 1 because of the
  continuous-wave flag. Require mask 23 exactly plus DATA and CBC_CAT1.
  This is a stress test with the persistent hardware tones left in.

Use the previous lock's disjoint GPS partitions, waveforms, event list,
amplitude arms, scrambling, trial statistic and thresholds without changes.
Use the same phase sequence for comparability. Record both results including
failed coverage or poor false-positive calibration; do not select between
detectors, combine them, or unblind any event on the basis of this pilot.
The off-source time series are real; the ringdowns are injections. No
full-signal SNR is a measurement of how loud the actual 220 mode was.
