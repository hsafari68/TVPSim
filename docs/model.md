# Model and numerics

## Resin state

TVPSim represents a resin by four local concentrations and its temperature. The material defines the initial reactive-bond, photoinitiator, and oxygen concentrations. The radical concentration starts at zero in the slab model and can be specified in a volume simulation.

| Symbol | Field name | Meaning | Stored units |
| --- | --- | --- | --- |
| $M$ | `M` | Unreacted polymerizable C=C groups | mol m⁻³ |
| $P$ | `PI` | Photoinitiator (camphorquinone in the supplied material) | mol m⁻³ |
| $Z$ | `Z` | Dissolved oxygen | mol m⁻³ |
| $R$ | `R` | Active radicals, represented by a single population | mol m⁻³ |
| $T$ | `T` | Temperature | K |
| $X$ | `conversion` | Double-bond conversion, $1-M/M_0$ | fraction |
| $n$ | `refractive_index` | Refractive index at a specified wavelength, derived from conversion | dimensionless |

## Light and reaction kinetics

The one-dimensional slab receives a prescribed incident irradiance. TVPSim uses the Beer–Lambert law to calculate the mean irradiance in each cell. In dynamic-optics mode the absorption along the optical path evolves with the photoinitiator concentration. The ATR observable averages the predicted conversion in the sampling region at the crystal face.

In three dimensions the input is a local fluence **rate** for each optical frame. TomoPrint has already propagated the light to each voxel. The solver converts mW cm⁻² to W m⁻², applies the selected delivered-light multiplier once, and uses the resulting local rate $I$ to drive the chemistry. An integrated dose in mJ cm⁻² loses the time dependence required by the reaction model.

For a decadic extinction coefficient $\varepsilon$ in L mol⁻¹ cm⁻¹, the molar absorption coefficient is $\kappa \approx 2.3 \times 0.1\varepsilon$ in m² mol⁻¹. With wavelength $\lambda$ in metres, the absorption rate per mole of initiator is $k_{\rm abs}=\kappa I\lambda/(N_Ahc)$. The effective initiation coefficient $\psi$ (`initiation_yield`) controls radical production. The bleaching coefficient $\beta$ (`bleaching_yield`) controls photoinitiator consumption.

$$
\begin{aligned}
\partial_t P &= -\beta k_{\rm abs}P, \\
\partial_t M &= -k_pMR, \\
\partial_t R &= 2\psi k_{\rm abs}P-k_zZR-2k_tR^2, \\
\partial_t Z &= \nabla\!\cdot(D_Z\nabla Z)-k_zZR, \\
\rho C_p\,\partial_t T &= \nabla\!\cdot(k_{\rm th}\nabla T)+\Delta H\,k_pMR+\kappa P I .
\end{aligned}
$$

The last two terms in the heat balance give the volumetric rates of heat generation from polymerization and optical absorption. The reaction enthalpy $\Delta H$ is the heat released per mole of reacted double bonds. Propagation and termination rates depend on free volume and temperature. Quenching uses a temperature-dependent rate. Oxygen diffusivity depends on the change in free volume from the initial resin state. Transient thermal mode includes conduction and local heat generation. Adiabatic mode retains local heating, and isothermal mode holds temperature fixed.

## Reference resin

The included BisGMA/TEGDMA material uses formulation-based values for the initial concentration of reactive bonds and camphorquinone. The initial oxygen concentration of 1.02 mol m⁻³ is an estimate based on air-saturated TEGDMA. The six parameters in the calibration example govern effective initiation, propagation and free-volume effects. Both 3D examples use their fitted values from the 460 nm calibration. Several fixed inputs are transferred from measurements or models of other formulations.

| Model input | Basis in the included material |
| --- | --- |
| Photoinitiator absorption and bleaching | The model uses a CQ extinction coefficient of 46 L mol⁻¹ cm⁻¹, reported near 470 nm, as an approximation at 460 nm. The assumed CQ bleaching yield is 0.07. [Chen, Ferracane and Prahl](https://doi.org/10.1016/j.dental.2006.06.005) |
| Oxygen diffusion and radical kinetics | The initial oxygen diffusivity of 3.34 × 10⁻¹¹ m² s⁻¹ and the reference termination and quenching coefficients are adopted from the VirtualVAM resin model. [Weisgraber et al.](https://doi.org/10.1002/admt.202301054) |
| Conversion-dependent oxygen transport | The free-volume sensitivity `Az = 0.037628` is adopted from an HDDA formulation. [El Halabi et al.](https://doi.org/10.1002/aic.18490) |

For background on coupling photopolymerization to heat and mass transport in thick films, see [Goodner and Bowman](https://doi.org/10.1016/S0009-2509(01)00287-1).

## Time stepping and geometry

The solver advances from time zero. It places step boundaries at changes in illumination, at shutter closure, and at requested save times. The `dt_max_s` setting limits the integration step. The 3D solver can use a separate `dt_dark_max_s` after shutter closure. Saving fewer fields or requesting a late first snapshot still evolves the full state over the preceding exposure. Radicals present at shutter closure can continue reacting in the dark.

Each step comprises a half transport step, a full local reaction step, and a second half transport step. The reaction solve uses an implicit update for the coupled balances. In three dimensions, transport uses directional solves on a cell-centered Cartesian grid. The backward-Euler substeps give first-order temporal accuracy. To assess time resolution for a new resin or light sequence, reduce `dt_max_s` and compare conversion or temperature at the same physical times.

Three-dimensional fields are stored along `(time, z, y, x)`. Grid geometry stores voxel spacing and the lower **edge** of the first voxel in metres along `(z, y, x)`. A voxel center on an axis is at `origin + (index + 0.5) * spacing`. The resin mask defines active cells. Oxygen and thermal boundary conditions can be set on each outer face and on the interface with inactive cells.

For the calibration observable and experimental setup see [Calibration](calibration.md). For saved fields and a worked lattice exposure see [3D simulation and visualization](volume.md).
