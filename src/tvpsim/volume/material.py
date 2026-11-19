"""Material parameters for simulations with prescribed local fluence rate."""
from __future__ import annotations

import math
from numbers import Real

from ..kinetics import absorption_per_PI, LN10
from ..parameters import Material, PARAMETER_NAMES


def configure_material(
    material: Material,
    *,
    wavelength_nm: float | None = None,
    epsilon_M_cm: float | None = None,
    absorption_coefficient_mm_inv: float | None = None,
    **parameters: float,
) -> Material:
    """Return a copy of the material with the supplied optical and kinetic values.

    Pass any Material parameter by name. As an alternative to epsilon_M_cm,
    provide the initial initiator absorption coefficient in mm^-1. Conversion
    uses the initial PI concentration (mol/m^3) after applying any overrides.
    The solver evaluates local absorption as the initiator bleaches.
    """
    if not isinstance(material, Material):
        raise TypeError('material must be a TVPSim Material, e.g. calibrated_material()')
    unknown = set(parameters) - set(PARAMETER_NAMES)
    if unknown:
        raise TypeError('Unknown TVPSim material parameter(s): ' + ', '.join(sorted(unknown)))
    if epsilon_M_cm is not None and absorption_coefficient_mm_inv is not None:
        raise ValueError('Specify either epsilon_M_cm or absorption_coefficient_mm_inv, not both')

    def number(name, value):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f'{name} must be a real scalar')
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f'{name} must be finite')
        return result

    changes = {name: number(name, value) for name, value in parameters.items()}
    if wavelength_nm is not None:
        changes['wavelength_nm'] = number('wavelength_nm', wavelength_nm)
    if epsilon_M_cm is not None:
        changes['epsilon_M_cm'] = number('epsilon_M_cm', epsilon_M_cm)
    if absorption_coefficient_mm_inv is not None:
        mu0 = number('absorption_coefficient_mm_inv', absorption_coefficient_mm_inv)
        pi0 = changes.get('PI0', material.PI0)
        if mu0 <= 0.:
            raise ValueError('absorption_coefficient_mm_inv must be positive in the current CQ model')
        if not math.isfinite(pi0) or pi0 <= 0.:
            raise ValueError('PI0 must be finite and positive to convert initial CQ absorption')
        changes['epsilon_M_cm'] = mu0 * 1000. / (LN10 * 0.1 * pi0)
    return (material.updated(**changes) if changes else material).validate()


def material_optical_summary(material: Material) -> dict:
    """Report the actual TVPSim inputs, without consulting upstream metadata."""
    material.validate()
    return {
        'parameter_source': 'TVPSim Material',
        'wavelength_nm': float(material.wavelength_nm),
        'epsilon_M_cm': float(material.epsilon_M_cm),
        'PI0_mol_m3': float(material.PI0),
        'initial_CQ_absorption_mm_inv': float(absorption_per_PI(material) * material.PI0 / 1000.),
        'path_attenuation_applied_by_tvpsim': False,
    }
