## Agreement per node

| autocal node | estimator | runs | both ok | both not ok | ok only by autocal | ok only by new rule |
|---|---|---|---|---|---|---|
| readout.res_spec | ResonatorSpectroscopy | 1 | 1 | 0 | 0 | 0 |
| readout.single_shot | Histogram | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_spec | PulseProbeSpectroscopy | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_ramsey | Ramsey | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_amprabi | AmplitudeRabi | 5 | 5 | 0 | 0 | 0 |
| qubit.ge_ramsey_fine | Ramsey | 5 | 5 | 0 | 0 | 0 |
| qubit.t1_ge | T1 | 5 | 5 | 0 | 0 | 0 |
| qubit.ef_spec | PulseProbeSpectroscopy | 5 | 5 | 0 | 0 | 0 |
| qubit.ef_ramsey | Ramsey | 6 | 5 | 1 | 0 | 0 |
| qubit.ef_amprabi | AmplitudeRabi | 5 | 5 | 0 | 0 | 0 |
| qubit.ef_ramsey_fine | Ramsey | 5 | 5 | 0 | 0 | 0 |
| qubit.t1_ef | T1 | 5 | 4 | 0 | 1 | 0 |
| qubit.single_shot_final | Histogram | 5 | 5 | 0 | 0 | 0 |
| ladder.*.qspec | PulseProbeSpectroscopy | 10 | 6 | 4 | 0 | 0 |
| ladder.*.ramsey | Ramsey | 14 | 14 | 0 | 0 | 0 |
| ladder.*.amprabi | AmplitudeRabi | 14 | 14 | 0 | 0 | 0 |
| ladder.*.lenrabi | LengthRabiGeneralF0g1 | 10 | 10 | 0 | 0 | 0 |
| ladder.*.lenrabi_final | LengthRabiGeneralF0g1 | 9 | 9 | 0 | 0 | 0 |
| manipulate.parity_freq | PulseProbeSpectroscopy | 4 | 4 | 0 | 0 | 0 |
| manipulate.cavity_ramsey | Ramsey | 7 | 5 | 2 | 0 | 0 |
| manipulate.single_shot_ar | Histogram | 5 | 5 | 0 | 0 | 0 |
| storage.*.spec | PulseProbeSpectroscopy | 69 | 30 | 34 | 2 | 3 |
| storage_rabi.M1-S1.len_rabi | LengthRabiGeneralF0g1 | 2 | 0 | 0 | 2 | 0 |
| storage_rabi.M1-S7.len_rabi | LengthRabiGeneralF0g1 | 3 | 0 | 3 | 0 | 0 |
| storage_rabi.M1-S5.len_rabi | LengthRabiGeneralF0g1 | 3 | 1 | 2 | 0 | 0 |
| storage_rabi.M1-S6.len_rabi | LengthRabiGeneralF0g1 | 3 | 0 | 2 | 1 | 0 |
| storage_rabi.M1-S4.len_rabi | LengthRabiGeneralF0g1 | 1 | 0 | 0 | 1 | 0 |
| storage_rabi.M1-S2.len_rabi | LengthRabiGeneralF0g1 | 1 | 1 | 0 | 0 | 0 |
| storage_rabi.M1-S3.len_rabi | LengthRabiGeneralF0g1 | 1 | 1 | 0 | 0 | 0 |
| storage.*.len_rabi | LengthRabiGeneralF0g1 | 2 | 2 | 0 | 0 | 0 |
| **all** | | 220 | 162 | 48 | 7 | 3 |

## Runs (disagreements first)

| node | run | started | autocal | new | autocal value | new value | autocal reason | new reason |
|---|---|---|---|---|---|---|---|---|
| qubit.t1_ef **differ** | cy5qj.4 | 2026-12-11 18:49 | ok | no | 119.7 | 22.41 |  | T1 = 22.4 us too short for the scan (span 490 us, step 5 us) |
| storage.M1-S4.spec **differ** | c7xwr | 2026-12-12 17:21 | no | ok | 880.1 | 879.9 | low signal-to-noise |  |
| storage.M1-S4.spec **differ** | c7xwr.2 | 2026-12-12 17:23 | ok | no | 881.1 | 880.3 |  | the fit is not on the visible feature: largest deviation of the data at 881.17, nearest model extremum 0.869 away (> full width + step) |
| storage.M1-S4.spec **differ** | c4894 | 2026-12-13 22:46 | no | ok | 878.8 | 878.7 | low signal-to-noise |  |
| storage.M1-S6.spec **differ** | cv4th | 2026-12-12 14:54 | ok | no | 1236 | 1236 |  | width not resolved and only 0 point(s) of the line stand out from the noise (need 2): one point cannot be told from a glitch |
| storage.M1-S7.spec **differ** | ch9vv.2 | 2026-12-12 20:57 | no | ok | 1449 | 1449 | change +21.8825 larger than the limit (6.0) |  |
| storage_rabi.M1-S1.len_rabi **differ** | cbj9d | 2026-12-12 23:53 | ok | no | 1.111 | 1.111 |  | swap too shallow (detuned?): depth 0.35 of the readout g-e span < 0.6 |
| storage_rabi.M1-S1.len_rabi **differ** | cr9wd | 2026-12-13 18:19 | ok | no | 1.086 | 1.086 |  | swap too shallow (detuned?): depth 0.48 of the readout g-e span < 0.6 |
| storage_rabi.M1-S4.len_rabi **differ** | c8bht | 2026-12-13 18:18 | ok | no | 1.167 | 1.167 |  | swap too shallow (detuned?): depth 0.45 of the readout g-e span < 0.6 |
| storage_rabi.M1-S6.len_rabi **differ** | cc75h | 2026-12-13 18:22 | ok | no | 0.1232 | 0.1232 |  | oscillation too fast for the scan step: 3.9 points per period < 6 |
| ladder.e0-f0.amprabi | c6azd.8 | 2026-12-11 23:02 | ok | ok | 5608 | 5608 |  |  |
| ladder.e0-f0.amprabi | cyc74.8 | 2026-12-12 14:12 | ok | ok | 5559 | 5559 |  |  |
| ladder.e0-f0.amprabi | cq29e.8 | 2026-12-13 11:39 | ok | ok | 5603 | 5603 |  |  |
| ladder.e0-f0.ramsey | c6azd.7 | 2026-12-11 23:01 | ok | ok | 0.1952 | 0.1952 |  |  |
| ladder.e0-f0.ramsey | cyc74.7 | 2026-12-12 14:11 | ok | ok | 0.1993 | 0.1993 |  |  |
| ladder.e0-f0.ramsey | cq29e.7 | 2026-12-13 11:38 | ok | ok | 0.1856 | 0.1856 |  |  |
| ladder.e1-f1.amprabi | cf96b.7 | 2026-12-11 23:18 | ok | ok | 5508 | 5508 |  |  |
| ladder.e1-f1.amprabi | c56vc.7 | 2026-12-12 14:26 | ok | ok | 5600 | 5600 |  |  |
| ladder.e1-f1.amprabi | chvt5.7 | 2026-12-13 12:05 | ok | ok | 5671 | 5671 |  |  |
| ladder.e1-f1.ramsey | cf96b.6 | 2026-12-11 23:17 | ok | ok | 0.2071 | 0.2071 |  |  |
| ladder.e1-f1.ramsey | c56vc.6 | 2026-12-12 14:25 | ok | ok | 0.1886 | 0.1886 |  |  |
| ladder.e1-f1.ramsey | chvt5.6 | 2026-12-13 12:04 | ok | ok | 0.1771 | 0.1771 |  |  |
| ladder.e2-f2.amprabi | crjr8.7 | 2026-12-11 23:35 | ok | ok | 5523 | 5523 |  |  |
| ladder.e2-f2.ramsey | crjr8.6 | 2026-12-11 23:34 | ok | ok | 0.2056 | 0.2056 |  |  |
| ladder.f0-g1.lenrabi | c6azd.13 | 2026-12-11 23:08 | ok | ok | 0.4922 | 0.4922 |  |  |
| ladder.f0-g1.lenrabi | c2mqj.2 | 2026-12-12 09:33 | ok | ok | 0.4914 | 0.4914 |  |  |
| ladder.f0-g1.lenrabi | cyc74.13 | 2026-12-12 14:18 | ok | ok | 0.5332 | 0.5332 |  |  |
| ladder.f0-g1.lenrabi | cq29e.13 | 2026-12-13 11:45 | ok | ok | 0.5189 | 0.5189 |  |  |
| ladder.f0-g1.lenrabi_final | c6azd.17 | 2026-12-11 23:14 | ok | ok | 0.4981 | 0.4981 |  |  |
| ladder.f0-g1.lenrabi_final | c2mqj.6 | 2026-12-12 09:39 | ok | ok | 0.4914 | 0.4914 |  |  |
| ladder.f0-g1.lenrabi_final | cyc74.16 | 2026-12-12 14:22 | ok | ok | 0.5364 | 0.5364 |  |  |
| ladder.f0-g1.lenrabi_final | c54mm.3 | 2026-12-13 12:00 | ok | ok | 0.5373 | 0.5373 |  |  |
| ladder.f0-g1.qspec | c6vg2.11 | 2026-12-11 18:57 | no | no | 1990 | 1990 | low signal-to-noise | low signal-to-noise: 5.0 < 5.0 |
| ladder.f0-g1.qspec | c6azd.11 | 2026-12-11 23:03 | ok | ok | 1990 | 1990 |  |  |
| ladder.f0-g1.qspec | crf76.2 | 2026-12-12 09:28 | no | no | 1990 | 1990 | low signal-to-noise | low signal-to-noise: 4.4 < 5.0 |
| ladder.f0-g1.qspec | cyc74.11 | 2026-12-12 14:14 | ok | ok | 2002 | 2002 |  |  |
| ladder.f0-g1.qspec | cq29e.11 | 2026-12-13 11:40 | ok | ok | 2001 | 2001 |  |  |
| ladder.f1-g2.lenrabi | cf96b.12 | 2026-12-11 23:23 | ok | ok | 0.3415 | 0.3415 |  |  |
| ladder.f1-g2.lenrabi | c95a2.10 | 2026-12-12 09:51 | ok | ok | 0.3423 | 0.3423 |  |  |
| ladder.f1-g2.lenrabi | c6vc4.2 | 2026-12-12 14:44 | ok | ok | 0.3673 | 0.3673 |  |  |
| ladder.f1-g2.lenrabi | ct9s4 | 2026-12-12 15:15 | ok | ok | 0.377 | 0.377 |  |  |
| ladder.f1-g2.lenrabi | c3tf8.2 | 2026-12-13 12:08 | ok | ok | 0.3472 | 0.3472 |  |  |
| ladder.f1-g2.lenrabi_final | cf96b.17 | 2026-12-11 23:31 | ok | ok | 0.3471 | 0.3471 |  |  |
| ladder.f1-g2.lenrabi_final | c95a2.14 | 2026-12-12 09:57 | ok | ok | 0.3437 | 0.3437 |  |  |
| ladder.f1-g2.lenrabi_final | cw4h2.2 | 2026-12-12 15:35 | ok | ok | 0.3779 | 0.3779 |  |  |
| ladder.f1-g2.lenrabi_final | c3tf8.8 | 2026-12-13 12:31 | ok | ok | 0.3731 | 0.3731 |  |  |
| ladder.f1-g2.qspec | cf96b.10 | 2026-12-11 23:19 | ok | ok | 1989 | 1989 |  |  |
| ladder.f1-g2.qspec | c95a2.8 | 2026-12-12 09:47 | ok | ok | 1989 | 1989 |  |  |
| ladder.f1-g2.qspec | c56vc.10 | 2026-12-12 14:28 | no | no | 2002 | 2002 | low signal-to-noise | low signal-to-noise: 2.3 < 5.0 |
| ladder.f1-g2.qspec | c56vc.11 | 2026-12-12 14:30 | no | no | 2002 | 2002 | low signal-to-noise | low signal-to-noise: 2.8 < 5.0 |
| ladder.f2-g3.lenrabi | crjr8.12 | 2026-12-11 23:41 | ok | ok | 0.2769 | 0.2769 |  |  |
| ladder.f2-g3.lenrabi_final | crjr8.16 | 2026-12-11 23:47 | ok | ok | 0.2803 | 0.2803 |  |  |
| ladder.f2-g3.qspec | crjr8.10 | 2026-12-11 23:36 | ok | ok | 1989 | 1989 |  |  |
| ladder.g0-e0.amprabi | c6azd.3 | 2026-12-11 22:59 | ok | ok | 6851 | 6851 |  |  |
| ladder.g0-e0.amprabi | cyc74.3 | 2026-12-12 14:09 | ok | ok | 6821 | 6822 |  |  |
| ladder.g0-e0.amprabi | cq29e.3 | 2026-12-13 11:36 | ok | ok | 6810 | 6811 |  |  |
| ladder.g0-e0.ramsey | c6azd.2 | 2026-12-11 22:58 | ok | ok | 0.1945 | 0.1945 |  |  |
| ladder.g0-e0.ramsey | cyc74.2 | 2026-12-12 14:08 | ok | ok | 0.1952 | 0.1952 |  |  |
| ladder.g0-e0.ramsey | cq29e.2 | 2026-12-13 11:35 | ok | ok | 0.1934 | 0.1934 |  |  |
| ladder.g1-e1.amprabi | cf96b.3 | 2026-12-11 23:15 | ok | ok | 6733 | 6734 |  |  |
| ladder.g1-e1.amprabi | c56vc.3 | 2026-12-12 14:24 | ok | ok | 6713 | 6713 |  |  |
| ladder.g1-e1.amprabi | chvt5.3 | 2026-12-13 12:03 | ok | ok | 6762 | 6763 |  |  |
| ladder.g1-e1.ramsey | cf96b.2 | 2026-12-11 23:15 | ok | ok | 0.2056 | 0.2056 |  |  |
| ladder.g1-e1.ramsey | c56vc.2 | 2026-12-12 14:23 | ok | ok | 0.1802 | 0.1802 |  |  |
| ladder.g1-e1.ramsey | chvt5.2 | 2026-12-13 12:02 | ok | ok | 0.1821 | 0.1821 |  |  |
| ladder.g2-e2.amprabi | crjr8.3 | 2026-12-11 23:33 | ok | ok | 6747 | 6747 |  |  |
| ladder.g2-e2.ramsey | crjr8.2 | 2026-12-11 23:32 | ok | ok | 0.2101 | 0.2101 |  |  |
| manipulate.cavity_ramsey | c4qm9.3 | 2026-12-11 23:51 | ok | ok | 3.066 | 3.066 |  |  |
| manipulate.cavity_ramsey | cq9vj | 2026-12-12 00:02 | ok | ok | 3 | 3 |  |  |
| manipulate.cavity_ramsey | c247a.3 | 2026-12-12 10:02 | no | no | 3.189 | 3.189 | low signal-to-noise | low signal-to-noise: 1.4 < 2.5 |
| manipulate.cavity_ramsey | cxrw6 | 2026-12-12 10:05 | no | no | 3.131 | 3.131 | low signal-to-noise | low signal-to-noise: 1.6 < 2.5 |
| manipulate.cavity_ramsey | cyhn2 | 2026-12-12 10:08 | ok | ok | 2.979 | 2.979 |  |  |
| manipulate.cavity_ramsey | c928y.3 | 2026-12-12 17:01 | ok | ok | 2.998 | 2.998 |  |  |
| manipulate.cavity_ramsey | cz3pt.3 | 2026-12-13 12:37 | ok | ok | 3.097 | 3.097 |  |  |
| manipulate.parity_freq | c4qm9.2 | 2026-12-11 23:49 | ok | ok | 4993 | 4993 |  |  |
| manipulate.parity_freq | c247a.2 | 2026-12-12 10:00 | ok | ok | 4993 | 4993 |  |  |
| manipulate.parity_freq | c928y.2 | 2026-12-12 16:59 | ok | ok | 4980 | 4980 |  |  |
| manipulate.parity_freq | cz3pt.2 | 2026-12-13 12:34 | ok | ok | 4982 | 4982 |  |  |
| manipulate.single_shot_ar | c4qm9.4 | 2026-12-11 23:54 | ok | ok | 0.9844 | 0.9846 |  |  |
| manipulate.single_shot_ar | cq9vj.2 | 2026-12-12 00:04 | ok | ok | 0.9849 | 0.9851 |  |  |
| manipulate.single_shot_ar | cyhn2.2 | 2026-12-12 10:10 | ok | ok | 0.9858 | 0.9863 |  |  |
| manipulate.single_shot_ar | c928y.4 | 2026-12-12 17:03 | ok | ok | 0.9803 | 0.9809 |  |  |
| manipulate.single_shot_ar | cz3pt.4 | 2026-12-13 12:39 | ok | ok | 0.9861 | 0.9861 |  |  |
| qubit.ef_amprabi | cy5qj.2 | 2026-12-11 18:47 | ok | ok | 5691 | 5691 |  |  |
| qubit.ef_amprabi | cw3dh.9 | 2026-12-11 22:55 | ok | ok | 5626 | 5627 |  |  |
| qubit.ef_amprabi | cmk8m.9 | 2026-12-12 14:04 | ok | ok | 5656 | 5656 |  |  |
| qubit.ef_amprabi | cwyx6.9 | 2026-12-12 15:55 | ok | ok | 5646 | 5646 |  |  |
| qubit.ef_amprabi | cq8k7.9 | 2026-12-13 11:32 | ok | ok | 5614 | 5615 |  |  |
| qubit.ef_ramsey | cbw8r.7 | 2026-12-11 18:41 | no | no | 0.02245 | 0.02245 | fringe frequency out of band (detuning too large) | fringe frequency 0.02245 MHz outside 0.25-1.75 x ramsey_freq 0.1 MHz |
| qubit.ef_ramsey | cy5qj | 2026-12-11 18:46 | ok | ok | 0.09144 | 0.09144 |  |  |
| qubit.ef_ramsey | cw3dh.8 | 2026-12-11 22:54 | ok | ok | 0.078 | 0.078 |  |  |
| qubit.ef_ramsey | cmk8m.8 | 2026-12-12 14:04 | ok | ok | 0.08164 | 0.08164 |  |  |
| qubit.ef_ramsey | cwyx6.8 | 2026-12-12 15:54 | ok | ok | 0.05728 | 0.05728 |  |  |
| qubit.ef_ramsey | cq8k7.8 | 2026-12-13 11:31 | ok | ok | 0.09762 | 0.09762 |  |  |
| qubit.ef_ramsey_fine | cy5qj.3 | 2026-12-11 18:48 | ok | ok | 0.1132 | 0.1132 |  |  |
| qubit.ef_ramsey_fine | cw3dh.10 | 2026-12-11 22:56 | ok | ok | 0.1054 | 0.1054 |  |  |
| qubit.ef_ramsey_fine | cmk8m.10 | 2026-12-12 14:06 | ok | ok | 0.09165 | 0.09165 |  |  |
| qubit.ef_ramsey_fine | cwyx6.10 | 2026-12-12 15:57 | ok | ok | 0.09724 | 0.09724 |  |  |
| qubit.ef_ramsey_fine | cq8k7.10 | 2026-12-13 11:33 | ok | ok | 0.1147 | 0.1147 |  |  |
| qubit.ef_spec | cbw8r.6 | 2026-12-11 18:40 | ok | ok | 3419 | 3419 |  |  |
| qubit.ef_spec | cw3dh.7 | 2026-12-11 22:53 | ok | ok | 3420 | 3420 |  |  |
| qubit.ef_spec | cmk8m.7 | 2026-12-12 14:03 | ok | ok | 3420 | 3420 |  |  |
| qubit.ef_spec | cwyx6.7 | 2026-12-12 15:54 | ok | ok | 3420 | 3420 |  |  |
| qubit.ef_spec | cq8k7.7 | 2026-12-13 11:30 | ok | ok | 3420 | 3420 |  |  |
| qubit.ge_amprabi | cbw8r.3 | 2026-12-11 18:38 | ok | ok | 6897 | 6898 |  |  |
| qubit.ge_amprabi | cw3dh.4 | 2026-12-11 22:51 | ok | ok | 6877 | 6877 |  |  |
| qubit.ge_amprabi | cmk8m.4 | 2026-12-12 14:01 | ok | ok | 6876 | 6876 |  |  |
| qubit.ge_amprabi | cwyx6.4 | 2026-12-12 15:52 | ok | ok | 6861 | 6861 |  |  |
| qubit.ge_amprabi | cq8k7.4 | 2026-12-13 11:28 | ok | ok | 6828 | 6829 |  |  |
| qubit.ge_ramsey | cbw8r.2 | 2026-12-11 18:37 | ok | ok | 1.059 | 1.059 |  |  |
| qubit.ge_ramsey | cw3dh.3 | 2026-12-11 22:50 | ok | ok | 1.064 | 1.064 |  |  |
| qubit.ge_ramsey | cmk8m.3 | 2026-12-12 14:00 | ok | ok | 1.139 | 1.139 |  |  |
| qubit.ge_ramsey | cwyx6.3 | 2026-12-12 15:51 | ok | ok | 1.102 | 1.102 |  |  |
| qubit.ge_ramsey | cq8k7.3 | 2026-12-13 11:27 | ok | ok | 1.041 | 1.041 |  |  |
| qubit.ge_ramsey_fine | cbw8r.4 | 2026-12-11 18:40 | ok | ok | 0.1051 | 0.1051 |  |  |
| qubit.ge_ramsey_fine | cw3dh.5 | 2026-12-11 22:52 | ok | ok | 0.1049 | 0.1049 |  |  |
| qubit.ge_ramsey_fine | cmk8m.5 | 2026-12-12 14:02 | ok | ok | 0.1101 | 0.1101 |  |  |
| qubit.ge_ramsey_fine | cwyx6.5 | 2026-12-12 15:53 | ok | ok | 0.108 | 0.108 |  |  |
| qubit.ge_ramsey_fine | cq8k7.5 | 2026-12-13 11:29 | ok | ok | 0.1027 | 0.1027 |  |  |
| qubit.ge_spec | cbw8r | 2026-12-11 18:37 | ok | ok | 3563 | 3563 |  |  |
| qubit.ge_spec | cw3dh.2 | 2026-12-11 22:49 | ok | ok | 3563 | 3563 |  |  |
| qubit.ge_spec | cmk8m.2 | 2026-12-12 13:59 | ok | ok | 3563 | 3563 |  |  |
| qubit.ge_spec | cwyx6.2 | 2026-12-12 15:50 | ok | ok | 3563 | 3563 |  |  |
| qubit.ge_spec | cq8k7.2 | 2026-12-13 11:26 | ok | ok | 3563 | 3563 |  |  |
| qubit.single_shot_final | cy5qj.5 | 2026-12-11 18:49 | ok | ok | 0.951 | 0.9512 |  |  |
| qubit.single_shot_final | cw3dh.12 | 2026-12-11 22:57 | ok | ok | 0.96 | 0.9602 |  |  |
| qubit.single_shot_final | cmk8m.12 | 2026-12-12 14:07 | ok | ok | 0.927 | 0.9272 |  |  |
| qubit.single_shot_final | cwyx6.12 | 2026-12-12 15:58 | ok | ok | 0.9334 | 0.9334 |  |  |
| qubit.single_shot_final | cq8k7.12 | 2026-12-13 11:34 | ok | ok | 0.9518 | 0.952 |  |  |
| qubit.t1_ef | cw3dh.11 | 2026-12-11 22:57 | ok | ok | 163.3 | 37.69 |  |  |
| qubit.t1_ef | cmk8m.11 | 2026-12-12 14:07 | ok | ok | 174 | 55.29 |  |  |
| qubit.t1_ef | cwyx6.11 | 2026-12-12 15:58 | ok | ok | 127.7 | 37.85 |  |  |
| qubit.t1_ef | cq8k7.11 | 2026-12-13 11:34 | ok | ok | 196 | 90.18 |  |  |
| qubit.t1_ge | cbw8r.5 | 2026-12-11 18:40 | ok | ok | 377.9 | 377.9 |  |  |
| qubit.t1_ge | cw3dh.6 | 2026-12-11 22:52 | ok | ok | 366.9 | 366.9 |  |  |
| qubit.t1_ge | cmk8m.6 | 2026-12-12 14:02 | ok | ok | 404 | 404 |  |  |
| qubit.t1_ge | cwyx6.6 | 2026-12-12 15:53 | ok | ok | 361.7 | 361.7 |  |  |
| qubit.t1_ge | cq8k7.6 | 2026-12-13 11:30 | ok | ok | 430.9 | 430.9 |  |  |
| readout.res_spec | cd758 | 2026-12-11 18:36 | ok | ok | 750.1 | 750.2 |  |  |
| readout.single_shot | cd758.2 | 2026-12-11 18:36 | ok | ok | 0.956 | 0.956 |  |  |
| readout.single_shot | cw3dh | 2026-12-11 22:48 | ok | ok | 0.9572 | 0.9572 |  |  |
| readout.single_shot | cmk8m | 2026-12-12 13:58 | ok | ok | 0.9482 | 0.9486 |  |  |
| readout.single_shot | cwyx6 | 2026-12-12 15:49 | ok | ok | 0.9374 | 0.9376 |  |  |
| readout.single_shot | cq8k7 | 2026-12-13 11:26 | ok | ok | 0.9512 | 0.9514 |  |  |
| storage.M1-S1.len_rabi | cga7h.3 | 2026-12-13 23:28 | ok | ok | 1.57 | 1.57 |  |  |
| storage.M1-S1.spec | cnb8w | 2026-12-12 11:49 | no | no | 342.2 | 342.2 | low signal-to-noise | low signal-to-noise: 3.9 < 5.0 |
| storage.M1-S1.spec | cd29r | 2026-12-12 11:55 | no | no | 341.9 | 341.9 | low signal-to-noise | low signal-to-noise: 2.6 < 5.0 |
| storage.M1-S1.spec | cnw86 | 2026-12-12 19:15 | ok | ok | 352.3 | 352.3 |  |  |
| storage.M1-S1.spec | cxr5z | 2026-12-12 21:01 | ok | ok | 352.3 | 352.3 |  |  |
| storage.M1-S1.spec | cg2az | 2026-12-12 22:00 | ok | ok | 352.3 | 352.3 |  |  |
| storage.M1-S1.spec | ct2nx | 2026-12-13 13:07 | ok | ok | 351.2 | 351.2 |  |  |
| storage.M1-S1.spec | cga7h | 2026-12-13 23:21 | ok | ok | 351.2 | 351.2 |  |  |
| storage.M1-S2.spec | cb655 | 2026-12-12 11:58 | ok | ok | 512.6 | 512.6 |  |  |
| storage.M1-S2.spec | c42qe | 2026-12-12 12:00 | no | no | 512.5 | 513.1 | width out of range | centre 513.067 at the edge of the scan [512.128, 513.104] (margin 5%) |
| storage.M1-S2.spec | cty3y | 2026-12-12 18:39 | no | no | 529.7 | 529.7 | low signal-to-noise | low signal-to-noise: 2.6 < 5.0 |
| storage.M1-S2.spec | cty3y.2 | 2026-12-12 18:41 | ok | ok | 524.3 | 524.3 |  |  |
| storage.M1-S2.spec | cgr6j | 2026-12-13 13:34 | ok | ok | 523.3 | 523.3 |  |  |
| storage.M1-S3.spec | czk2t | 2026-12-12 12:19 | ok | ok | 688.8 | 688.8 |  |  |
| storage.M1-S3.spec | cbks7 | 2026-12-12 12:28 | no | no | 688.5 | 689.1 | width out of range | width 0.294 outside [0.5 step, 0.25 x scan] = [0.004, 0.244] |
| storage.M1-S3.spec | ce23v | 2026-12-12 14:07 | ok | ok | 689.2 | 689.2 |  |  |
| storage.M1-S3.spec | c5vtc | 2026-12-12 14:51 | no | no | 688.7 | 689.3 | width out of range | width 0.332 outside [0.5 step, 0.25 x scan] = [0.006, 0.174] |
| storage.M1-S3.spec | c5vx6 | 2026-12-12 14:51 | no | no | 689 | 689.3 | width out of range | centre 689.334 at the edge of the scan [688.646, 689.342] (margin 5%) |
| storage.M1-S3.spec | c2zez | 2026-12-12 14:51 | no | no | 689.4 | 689.4 | center at the edge | centre 689.353 at the edge of the scan [688.646, 689.342] (margin 5%) |
| storage.M1-S3.spec | cavn2 | 2026-12-12 14:52 | no | no | 689.2 | 688.7 | width out of range | centre 688.678 at the edge of the scan [688.646, 689.342] (margin 5%) |
| storage.M1-S3.spec | cwa9v | 2026-12-12 14:52 | no | no | 688.9 | 689.3 | width out of range | low signal-to-noise: 3.7 < 5.0 |
| storage.M1-S3.spec | c5c8n | 2026-12-12 14:52 | no | no | 688.8 | 689.3 | width out of range | width 0.26 outside [0.5 step, 0.25 x scan] = [0.006, 0.174] |
| storage.M1-S3.spec | cbw4n | 2026-12-12 14:52 | no | no | 689.3 | 689.4 | center at the edge | centre 689.392 at the edge of the scan [688.646, 689.342] (margin 5%) |
| storage.M1-S3.spec | cv4ws | 2026-12-12 19:39 | ok | ok | 700.1 | 700.1 |  |  |
| storage.M1-S3.spec | ccz4q | 2026-12-13 14:00 | ok | ok | 698.9 | 698.9 |  |  |
| storage.M1-S4.len_rabi | c4894.4 | 2026-12-13 22:57 | ok | ok | 1.687 | 1.687 |  |  |
| storage.M1-S4.spec | cay34 | 2026-12-12 00:12 | ok | ok | 868.3 | 868.3 |  |  |
| storage.M1-S4.spec | cp84v | 2026-12-12 10:26 | ok | ok | 868.3 | 868.3 |  |  |
| storage.M1-S4.spec | cpnf2 | 2026-12-12 10:42 | no | no | 868.4 | 868.4 | width out of range | width 0.274 outside [0.5 step, 0.25 x scan] = [0.004, 0.244] |
| storage.M1-S4.spec | cvg59 | 2026-12-12 17:11 | no | no | 869 | 869 | low signal-to-noise | low signal-to-noise: 2.2 < 5.0 |
| storage.M1-S4.spec | cvg59.2 | 2026-12-12 17:12 | no | no | 861.5 | 861.5 | low signal-to-noise | low signal-to-noise: 1.0 < 5.0 |
| storage.M1-S4.spec | c5and | 2026-12-12 17:16 | no | no | 848.5 | 848.5 | change -7.88293 larger than the limit (6.0) | width not resolved and only 1 point(s) of the line stand out from the noise (need 2): one point cannot be told from a glitch |
| storage.M1-S4.spec | cyx6d | 2026-12-12 17:18 | no | no | 822.3 | 822.6 | center at the edge | centre 822.556 at the edge of the scan [820.2, 899.6] (margin 5%) |
| storage.M1-S4.spec | c9ced | 2026-12-13 14:46 | ok | ok | 878.9 | 879 |  |  |
| storage.M1-S4.spec | c4894.2 | 2026-12-13 22:48 | ok | ok | 878.7 | 878.7 |  |  |
| storage.M1-S5.spec | c3jwt | 2026-12-12 00:20 | ok | ok | 1044 | 1044 |  |  |
| storage.M1-S5.spec | cz3tg | 2026-12-12 12:45 | ok | ok | 1044 | 1044 |  |  |
| storage.M1-S5.spec | cer4d | 2026-12-12 12:53 | no | no | 1044 | 1044 | low signal-to-noise | low signal-to-noise: 4.1 < 5.0 |
| storage.M1-S5.spec | c66yb | 2026-12-12 14:52 | ok | ok | 1044 | 1044 |  |  |
| storage.M1-S5.spec | cd4k4 | 2026-12-12 14:52 | no | no | 1045 | 1045 | width out of range | width 0.285 outside [0.5 step, 0.25 x scan] = [0.006, 0.174] |
| storage.M1-S5.spec | c5bqt | 2026-12-12 14:53 | no | no | 1044 | 1045 | width out of range | centre 1044.79 at the edge of the scan [1044.1, 1044.79] (margin 5%) |
| storage.M1-S5.spec | cx7p8 | 2026-12-12 14:53 | no | no | 1044 | 1044 | low signal-to-noise | width 0.207 outside [0.5 step, 0.25 x scan] = [0.006, 0.174] |
| storage.M1-S5.spec | cc6yy | 2026-12-12 14:53 | no | no | 1044 | 1045 | width out of range | centre 1044.76 at the edge of the scan [1044.1, 1044.79] (margin 5%) |
| storage.M1-S5.spec | ccas8 | 2026-12-12 14:53 | no | no | 1044 | 1044 | width out of range | low signal-to-noise: 4.3 < 5.0 |
| storage.M1-S5.spec | ccj7s | 2026-12-12 14:53 | no | no | 1045 | 1045 | low signal-to-noise | centre 1044.79 at the edge of the scan [1044.1, 1044.79] (margin 5%) |
| storage.M1-S5.spec | ca98a | 2026-12-12 20:17 | ok | ok | 1056 | 1056 |  |  |
| storage.M1-S5.spec | cf5hb | 2026-12-13 15:45 | ok | ok | 1055 | 1055 |  |  |
| storage.M1-S6.spec | c4cxy | 2026-12-12 00:33 | ok | ok | 1236 | 1236 |  | width not resolved: narrower than the scan step 0.08, width <= 0.04 |
| storage.M1-S6.spec | cmfj3 | 2026-12-12 13:09 | ok | ok | 1236 | 1236 |  | width not resolved: narrower than the scan step 0.08, width <= 0.04 |
| storage.M1-S6.spec | c7z38 | 2026-12-12 13:18 | no | no | 1236 | 1236 | low signal-to-noise | low signal-to-noise: 2.4 < 5.0 |
| storage.M1-S6.spec | cgrk2 | 2026-12-12 14:53 | no | no | 1237 | 1236 | low signal-to-noise | low signal-to-noise: 2.9 < 5.0 |
| storage.M1-S6.spec | caw4k | 2026-12-12 14:53 | no | no | 1236 | 1236 | width out of range | low signal-to-noise: 3.9 < 5.0 |
| storage.M1-S6.spec | ce6m2 | 2026-12-12 14:54 | no | no | 1236 | 1237 | width out of range | centre 1236.69 at the edge of the scan [1236.03, 1236.72] (margin 5%) |
| storage.M1-S6.spec | cg2zh | 2026-12-12 14:54 | no | no | 1236 | 1237 | width out of range | centre 1236.7 at the edge of the scan [1236.03, 1236.72] (margin 5%) |
| storage.M1-S6.spec | cvdf5 | 2026-12-12 14:54 | no | no | 1237 | 1237 | low signal-to-noise | low signal-to-noise: 1.8 < 5.0 |
| storage.M1-S6.spec | cpp8z | 2026-12-12 14:54 | ok | ok | 1237 | 1237 |  |  |
| storage.M1-S6.spec | cdf6c | 2026-12-12 20:31 | ok | ok | 1248 | 1248 |  |  |
| storage.M1-S6.spec | c9x3c | 2026-12-12 21:27 | ok | ok | 1248 | 1248 |  |  |
| storage.M1-S6.spec | cj9r8 | 2026-12-13 16:31 | ok | ok | 1244 | 1244 |  |  |
| storage.M1-S7.spec | cv7vn | 2026-12-12 00:44 | ok | ok | 1414 | 1414 |  |  |
| storage.M1-S7.spec | cqt9d | 2026-12-12 13:29 | ok | ok | 1414 | 1414 |  |  |
| storage.M1-S7.spec | cthk4 | 2026-12-12 13:31 | no | no | 1414 | 1414 | width out of range | width 0.306 outside [0.5 step, 0.25 x scan] = [0.004, 0.244] |
| storage.M1-S7.spec | ch9vv | 2026-12-12 20:55 | no | no | 1443 | 1444 | center at the edge | centre 1443.53 at the edge of the scan [1411.02, 1442.78] (margin 5%) |
| storage.M1-S7.spec | c7qdn | 2026-12-12 22:30 | ok | ok | 1449 | 1449 |  |  |
| storage.M1-S7.spec | cw5ky | 2026-12-13 18:11 | no | no | 1435 | 1435 | low signal-to-noise | low signal-to-noise: 1.1 < 5.0 |
| storage.M1-S7.spec | cw5ky.2 | 2026-12-13 18:12 | no | no | 1457 | 1457 | low signal-to-noise | low signal-to-noise: 0.8 < 5.0 |
| storage_rabi.M1-S2.len_rabi | ckt6s | 2026-12-13 18:20 | ok | ok | 1.636 | 1.636 |  |  |
| storage_rabi.M1-S3.len_rabi | ccc63 | 2026-12-13 18:21 | ok | ok | 1.111 | 1.111 |  |  |
| storage_rabi.M1-S5.len_rabi | c22nj | 2026-12-13 00:44 | no | no | 0.6451 | 0.6451 | low signal-to-noise | low signal-to-noise: 1.1 < 4.0 |
| storage_rabi.M1-S5.len_rabi | c22nj.2 | 2026-12-13 00:45 | no | no | 0.6288 | 0.6288 | low signal-to-noise | low signal-to-noise: 2.1 < 4.0 |
| storage_rabi.M1-S5.len_rabi | c554t | 2026-12-13 18:23 | ok | ok | 2.27 | 2.27 |  |  |
| storage_rabi.M1-S6.len_rabi | c498k | 2026-12-13 00:49 | no | no | 0.5094 | 0.5094 | low signal-to-noise | low signal-to-noise: 1.5 < 4.0 |
| storage_rabi.M1-S6.len_rabi | c498k.2 | 2026-12-13 00:50 | no | no | 0.5338 | 0.5338 | low signal-to-noise | low signal-to-noise: 1.0 < 4.0 |
| storage_rabi.M1-S7.len_rabi | cbj9d.2 | 2026-12-12 23:54 | no | no | 0.06805 | 0.06805 | pi value outside the scan | pi length 0.06805 us outside the scan [0.02, 2.97] (margin 3%) |
| storage_rabi.M1-S7.len_rabi | cbj9d.3 | 2026-12-12 23:55 | no | no | 0.2633 | 0.2633 | pi value outside the scan | pi length 0.2633 us outside the scan [0.02, 8.87] (margin 3%) |
| storage_rabi.M1-S7.len_rabi | cbj9d.4 | 2026-12-12 23:56 | no | no | 65.77 | 65.77 | pi value outside the scan | pi length 65.77 us outside the scan [0.02, 26.57] (margin 3%) |

## Skipped (0)


