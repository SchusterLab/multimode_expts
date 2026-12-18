import matplotlib.pyplot as plt
import numpy as np

from experiments.qsim.qsim_base import QsimExperiment, QsimProgram
from experiments.trust import TrustRule
from fitting.contract import result_scalars
from fitting.display import show_fit
from fitting.ramsey import assess_ramsey, fit_ramsey


class QsimCavityT2Program(QsimProgram):
    def core_pulses(self):
        expt = self.cfg.expt

        wait_cycles = self.us2cycles(expt.wait)
        wait_us = self.cycles2us(wait_cycles)
        self.sync_all(wait_cycles)

        pulses = []
        if expt.ro_stor > 0:
            pulses.append(
                ["storage", f"M1-S{expt.ro_stor}", "pi", 0]
            )

        phase = (360 * expt.ramsey_freq * wait_us) % 360
        pulses += [
            ["multiphoton", "f0-g1", "pi", 0],
            ["multiphoton", "e0-f0", "pi", 0],
            ["multiphoton", "g0-e0", "hpi", phase],
        ]

        creator = self.get_prepulse_creator(pulses)
        self.custom_pulse(
            self.cfg, creator.pulse, prefix="t2_readout_"
        )
        self.sync_all()


class QsimCavityT2Experiment(TrustRule, QsimExperiment):
    def analyze(self, data=None, fit=True, **kwargs):
        """Ramsey of M1 (init_stor 0) or a storage mode: fitting.ramsey.assess_ramsey on the I channel at the
        programmed ramsey_freq (``TRUST``): ``self.trust_result`` and ``ramsey_*`` in the data dict; the Q channel's
        fit is ``self.fit_q``. T2* is ``decay``."""
        if data is None:
            data = self.data
        if not fit:
            self.trust_result = None
            return data
        t = np.asarray(data["xpts"], float)
        rf = float(self.cfg.expt.ramsey_freq)
        self.trust_result = assess_ramsey(t, data["avgi"], rf)
        self.fit_q = fit_ramsey(t, data["avgq"], rf)
        data.update(result_scalars(self.trust_result, "ramsey_"))
        return data

    def display(self, data=None, fit=True, **kwargs):
        if data is None:
            data = self.data
        if fit and getattr(self, "trust_result", None) is None:
            self.analyze(data)
        time = np.asarray(data["xpts"])
        _mode = self.cfg.expt.init_stor
        _name = "Manipulate" if _mode == 0 else f"Storage {_mode}"
        fig, axes = plt.subplots(2, 1, figsize=kwargs.get("figsize", (8, 6)), sharex=True)
        for ax, channel, res in ((axes[0], "avgi", getattr(self, "trust_result", None)),
                                 (axes[1], "avgq", getattr(self, "fit_q", None))):
            res = res if fit and res is not None else {}
            show_fit(time, data[channel], res, ax=ax, ylabel=channel,
                     title=(f"{_name} Ramsey, T2* {res.get('decay', np.nan):.1f} us" if res else f"{_name} Ramsey"))
        axes[1].set_xlabel("Wait time (us)")
        fig.tight_layout()
        plt.show()
        return fig, axes
