"""SI parameters: concentrations mol/m3, rates m3/(mol s), temperatures K.

Reference rates are rates at T_ref, BEFORE free-volume corrections. They are
not Arrhenius pre-exponential factors. Parameters carry no implicit dose scale.
"""
from dataclasses import dataclass, asdict, replace
import math
import numpy as np


@dataclass(frozen=True)
class Material:
    M0: float = 6107.9414
    PI0: float = 6.7708062
    Z0: float = 1.02
    kp_ref: float = 4.019
    kt_ref: float = 406.3
    kz_ref: float = 4.0e5
    initiation_yield: float = 0.8
    bleaching_yield: float = 0.07
    Ap: float = 1.801
    At: float = 10.94
    fc_p: float = 0.05972
    fc_t: float = 0.06434
    Rrd: float = 0.004
    Ep: float = 0.0
    Et: float = 0.0
    Ez: float = 0.0
    T_ref: float = 295.0
    alpha_m: float = 5.0e-4
    alpha_p: float = 7.5e-5
    Tg_m: float = 213.0
    Tg_p: float = 261.0
    rho_m: float = 1125.4434088
    rho_p: float = 1210.0
    D_oxygen: float = 3.34e-11
    Az: float = 0.037628
    rho_Cp: float = 1.91325379494e6
    thermal_conductivity: float = 0.2
    reaction_enthalpy: float = 57800.0
    epsilon_M_cm: float = 46.0
    wavelength_nm: float = 460.0

    def updated(self, **kwargs):
        return replace(self, **kwargs)

    def validate(self):
        nonnegative = {"Z0", "initiation_yield", "bleaching_yield", "Rrd",
                       "Ep", "Et", "Ez", "D_oxygen", "Az", "reaction_enthalpy"}
        for name, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in nonnegative:
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.initiation_yield > 1 or self.bleaching_yield > 1:
            raise ValueError("Yields are constrained to [0, 1]; radical source includes factor 2")
        return self


PARAMETER_NAMES = tuple(Material.__dataclass_fields__)
P_INDEX = {name: i for i, name in enumerate(PARAMETER_NAMES)}


def pack_material(material):
    material.validate()
    return np.array([getattr(material, name) for name in PARAMETER_NAMES], dtype=np.float64)


UNITS = {
    "M0": "mol m^-3 (reactive C=C)", "PI0": "mol m^-3 (CQ)", "Z0": "mol m^-3 (O2)",
    "kp_ref": "m^3 mol^-1 s^-1", "kt_ref": "m^3 mol^-1 s^-1",
    "kz_ref": "m^3 mol^-1 s^-1", "Ep": "J mol^-1", "Et": "J mol^-1", "Ez": "J mol^-1",
    "T_ref": "K", "Tg_m": "K", "Tg_p": "K", "alpha_m": "K^-1", "alpha_p": "K^-1",
    "rho_m": "kg m^-3", "rho_p": "kg m^-3", "D_oxygen": "m^2 s^-1",
    "rho_Cp": "J m^-3 K^-1", "thermal_conductivity": "W m^-1 K^-1",
    "reaction_enthalpy": "J mol^-1 (C=C)", "epsilon_M_cm": "L mol^-1 cm^-1",
    "wavelength_nm": "nm",
    "Rrd": "m^3 mol^-1",
}


ASSUMPTIONS = {
    "M0": "Concentration of reactive C=C groups in the starting formulation.",
    "PI0": "Initial camphorquinone concentration.",
    "Z0": "Dissolved oxygen estimate for air-saturated TEGDMA.",
    "kt_ref": "Reference termination coefficient before free-volume correction.",
    "kz_ref": "Reference oxygen-quenching coefficient.",
    "initiation_yield": "Effective radical generation coefficient in the 2*psi source term.",
    "bleaching_yield": "Camphorquinone disappearance yield.",
    "D_oxygen": "Oxygen diffusivity of the initial resin.",
    "Az": "Free-volume sensitivity of oxygen diffusivity.",
    "Ep": "Activation energy for propagation.",
    "Et": "Activation energy for termination.",
    "Ez": "Activation energy for oxygen quenching.",
    "Rrd": "Reaction-diffusion contribution to bimolecular termination.",
    "epsilon_M_cm": "Decadic molar extinction coefficient at the illumination wavelength.",
    "rho_Cp": "Volumetric heat capacity of the resin.",
    "Tg_m": "Monomer glass-transition temperature in the free-volume model.",
    "Tg_p": "Polymer glass-transition temperature in the free-volume model.",
}
