# SimuScatter

SimuScatter calculates coherent SAXS and nuclear SANS intensities from atomistic molecular dynamics trajectories. 

SimuScatter builds on the earlier tool, _simusaxs_. SimuScatter introducdes the ability to study neutron scattering, to control the output a bit more.

It keeps the original SimuSAXS and SimuSANS commands, with one set of routines for trajectory preparation, Fourier transforms, detector geometry, integration and output.

## Run the included example

Unpack the whole folder. From the directory containing `simuscatter.py`, use a Python environment with the packages in `requirements.txt`. The example has six layers separated by 2.8 nm. The sites are fictitious, so use it to check the software and geometry.

```bash
python -m pip install -r requirements.txt
python simuscatter.py --mode both -top examples/layers.gro -traj examples/layers.xtc \
    --planes yz -qmax 5 -int -pts 241 -plt -save -o results/layers
```

Open `results/layers_sans_yz_log.png` and `results/layers_saxs_yz_integrated.csv`. The full run writes about 100 MB with `-save`. Leave that switch off if you only want the detector images and profiles. The first run may take longer while Numba compiles and FFTW plans the transform.

For a check of the exact layer frequency on the periodic, unpadded grid, run

```bash
python simuscatter.py --mode both -top examples/layers.gro -traj examples/layers.xtc \
    --align none --planes yz -pad 0 --no-window -qmax 5 -plt -o results/native
```

The strongest axial reflection in the **2D array** should be at |q| = 2π/2.8 = 2.244 nm⁻¹ in both contrasts. The padded and windowed example above gives a brightest detector pixel near 2.33 nm⁻¹. Padding changes the sampling grid. A binned profile also reports bin centres. Check the native spacing and fit several data points around a peak when estimating a repeat.

## Use your trajectory

```bash
python simuscatter.py --mode both -top system.gro -traj production.xtc \
    -b 100 -s 5 -nt 8 -vox 0.05 -pad 20 --cell mean \
    --planes yz xy -qmin 0.2 -qmax 5 -int -pts 241 \
    -plt -save --normalization volume -o results/RM2914_110C
```

- Coordinates, box lengths and wavelengths are in **nm**. All reciprocal-space arguments and axes are in **nm⁻¹**. Multiply experimental q in Å⁻¹ by ten. Thus 0.22 Å⁻¹ is 2.2 nm⁻¹.
- Frame selection uses zero-based indices and an exclusive stop. The default `-e -1` includes the last frame. A single GRO or PDB can be passed directly with `-traj`.
- Only orthorhombic periodic cells are supported. Use `--box LX LY LZ` to supply a known orthorhombic box if it is missing. For a skew cell, first construct an equivalent orthorhombic system. Relabelling the lengths loses the shear.
- As in the source scripts, selected frames are rescaled to common cell lengths. The default `--cell max` uses each axis maximum. `--cell mean` uses each axis mean. Large rescalings can bias spacings. Separate different temperatures or phases before loading. The trajectory is loaded into memory.
- The default `--align y` assumes one whole mesogen per residue. MDTraj estimates a molecular axis from each multi-atom residue's inertia tensor. The leading eigenvector of the mean axis dyadic sets one rotation for the whole trajectory. Opposite axes reinforce one another. Ensure molecules are whole across periodic boundaries before this step. Use `--align none` for an already oriented box or `--director 0 0 1 --align y` to supply a known reference axis. In a tilted phase, the molecular director and layer normal can differ.
- The FFT runs in the cell frame. A rotation maps the sampled q vectors back to the cell frame when forming the detector view. This retains the actual periodic box and avoids bounding an arbitrarily rotated box in empty space.
- `--mode both` loads and prepares the trajectory once. The two transforms run sequentially to limit RAM. Output prefixes get `_saxs` and `_sans`. Single-mode runs use the prefix as supplied.

## Reprocess without running the FFT again

With `-save`, the saved 3D intensity precedes all detector operations, normalisation, masking and band-pass filtering. Pass the original prefix without a suffix for both modes.

```bash
python simuscatter.py --mode both -rld results/layers \
    --planes yz -qmin 0.15 -qmax 5 -int -pts 241 \
    --thickness 0.2 --sector 90 12 --azimuth 1.9 2.6 -o results/sectors
```

The following example uses a **single illustrative** neutron wavelength of 0.5 nm and Gaussian resolution σ = 0.06 nm⁻¹. Substitute instrument values for a real comparison.

```bash
python simuscatter.py --mode sans -rld results/layers_sans_sf.npz \
    --view ewald --wavelength 0.5 --resolution 0.06 \
    --planes yz -qmax 5 -int -pts 241 -plt -o results/neutron_detector
```

A single saved volume can also be loaded via its prefix. Use separate reloads for the two experimental wavelengths. The saved frame selection, box, alignment, atomic weights, window and subtraction remain fixed. Changing those requires a fresh trajectory run. A legacy `*_sf.npz` containing `sf, qx, qy, qz` loads without its density file. Legacy axes are treated as already aligned. Prior filtering cannot be undone, and only raw normalisation is available without metadata.

## Match the experiment

| Experimental question | Setting | Meaning |
| --- | --- | --- |
| Aligned sample, flat detector approximation | `--view slice` | Central reciprocal plane at zero beam component. Default in the unified driver. |
| Finite acceptance along the beam | `--thickness 0.2` | Trapezoidal average over a slab of total width 0.2 nm⁻¹ around a flat or curved section. |
| Appreciable Ewald curvature | `--view ewald --wavelength 0.5` | Forward branch with k = 2π/λ and q∥ = √(k² − q⊥²) − k. Radial profiles use the full magnitude of q. |
| Original integrated view | `--view projection` | Sum over the full sampled beam axis. Its scale depends on the number of planes. |
| Unoriented ensemble | `--powder` | Additional spherical-shell means of the native 3D volume. Independent of detector blur, slice and sector settings. |
| One pair of layer reflections | `--sector 90 12` | Average within ±12° of vertical and its opposite. Implies radial output. |
| Angular distribution | `--azimuth 1.9 2.6` | Full 0–360° means in an annulus. Use `--angle-bins` to set bin count. |
| Finite detector resolution | `--resolution 0.06` | Isotropic Gaussian standard deviation in the transverse q plane, applied before the circular stop. |

The first plane letter is vertical and the second is horizontal. For `yz`, the beam points along +x. Angles increase anticlockwise from the horizontal axis. A slab models a finite acceptance in q. True instrument resolution, wavelength spread, mosaic distributions and sample orientation distributions may need more detailed treatment. The model omits neutron incoherent background, attenuation, multiple scattering and absolute calibration.

## Controls retained from the original scripts

```bash
python simusaxs.py -top system.gro -traj production.xtc -qmax 5 -plt -o xray
python simusans.py -top system.gro -traj production.xtc -qmax 5 -plt -o neutron
python simuscatter.py --help
```

Both compatibility commands default to full projections. Add `--view slice` for the unified detector geometry. They use the corrections below, so old and new intensities may not match numerically. For a clean comparison, recompute all temperatures with the same version, model and processing settings.

- `-win` still **disables** the default Hamming window. The clearer spelling is `--no-window`. Windowing trades lower side lobes for a broader main peak. For a periodic commensurate system, compare against `--no-window -pad 0`.
- `-qmin` (alias `--beamstop`) masks a disc in each image. It keeps both coordinate axes outside the stop. `-qmax` sets the half-width of the square detector and the upper radial limit. The optional `-qmin_filt` and `-qmax_filt` apply to the full 3D magnitude at the sampled coordinates. No shifted mask is multiplied into an unshifted FFT.
- `-int -pts 241` linearly interpolates at the required detector samples. An odd size includes the centre. Native sampling is used by default. The original 3D cube interpolation has been replaced by plane-wise sampling to avoid a second large volume. Interpolation cannot recover detail finer than the original grid.
- `-plt` writes the radial mean. Automatic binning uses the finer displayed pixel spacing. Set `--bins N` for a common bin grid across samples. Empty bins have count zero and NaN intensity. Real zero measurements are retained in the CSV. Log plots omit nonpositive values.
- `-sym` averages mirror-related pixels in PNGs only. The original intensities and profile values are untouched. `-lines -annotate -qstep 1` adds labelled rings. `--no-plots` retains numerical files only.

## Density and intensity conventions

**SANS** uses the original periodic trilinear deposition of signed coherent scattering lengths, in fm. The supplied `neutron_scattering_lengths.txt` is in `simuscatter/data/`. A file of that name beside the launcher takes precedence, and `-atoms PATH` overrides both. Explicit D or D-numbered atoms use deuterium weights. Check the reported atom counts, especially for non-standard GRO labels. Use explicit hydrogens for comparison to protonated samples.

**SAXS** retains one Gaussian per atomic species. Its normalised, periodic sub-voxel stencil deposits exactly Z electrons to numerical precision. The support extends to at least `-sig` standard deviations on each side. This corrects loss of the last plane of odd-width kernels and species-dependent amplitude errors. The old three-column table remains supported as `Z / symbol / width_in_pm`, with the last column interpreted as σ as in SimuSAXS. Search order follows this list.

1. Explicit `--radii PATH`.
2. `atomic_radii.txt` beside the launcher.
3. `~/py_files/simusaxs/atomic_radii.txt`, then `~/code/simusaxs/atomic_radii.txt`.
4. Supplied `simuscatter/data/gaussian_widths_pm.txt`.

The fallback approximates the neutral-atom, low-q X-ray form factor by matching its curvature at the origin. For IT92 coefficients from Gemmi 0.7.5, σ (pm) = 100 √[Σ aᵢ bᵢ / (8π² (Σ aᵢ + c))]. This gives a single Gaussian, not the full four-term form factor at wider angles. Use `--radii` for consistent widths across machines. The chosen table is recorded in the settings.

**Forward scattering.** The array for a frame is W(ρ − μ), where μ = Σ Wρ / Σ W and W is the separable Hamming window or unity. This removes the uniform component even when the window is enabled. Padding follows this operation. The one residual round-off term at q = 0 is cleared. Use `--keep-mean` to retain the whole density. This choice changes low-q scattering. Check sensitivity if studying features near the box fundamental.

**Power.** The program averages |FFT|² over frames. Data are on a relative scale. The default `--normalization raw` leaves the frame mean unchanged. `atom` divides by the atom count and `volume` divides by the effective volume ΔV Σ W² in nm³. These factors do not turn a finite simulated Bragg spot into an absolute laboratory intensity. Keep grid, window, sample size, geometry and q bins consistent. In particular, do not compare a raw full projection to a slice. For temperature trends, compare consistently background-corrected areas in the same geometry. The radial CSV column `I_sum` is a sum of sampled pixels, not an integral over q or solid angle.

## Files and modules

| Suffix | Contents |
| --- | --- |
| `_sf.npz` | With `-save`, unfiltered 3D frame-mean power `sf`, centred axes `qx, qy, qz`, cell-to-lab `rotation` and JSON `metadata`. |
| `_edensity.npz` or `_ndensity.npz` | With `-save`, last unwindowed frame as `array` and voxel edges `voxel_nm`. Values are electrons or fm per voxel. Divide by voxel volume for a density. |
| `_yz.csv` and `_yz.npz` | Headerless image and its labelled equivalent with `intensity, q_row, q_col, q, plane`. The matrix `q` gives the magnitude per pixel. Masked positions are NaN. |
| `_yz_integrated.csv`, `_yz_azimuthal.csv`, `_powder.csv` | Coordinate, mean, valid count, sum, left and right edges. The angle column is in degrees. |
| `_settings.json` | Calculation metadata and the current processing settings. |
| `.png` and `_log.png` | Linear and logarithmic views, auto-scaled separately. Use the numerical files to compare intensities. |

The launchers call `simuscatter/cli.py`. The modules `trajectory.py`, `density.py`, `fourier.py`, `processing.py`, `integration.py` and `plotting.py` separate the trajectory, contrast model, FFT, detector, profiles and exports. The original NumPy, Numba, pyFFTW, MDTraj and Matplotlib workflow is retained. Keep the package and its data directory together on the cluster.

## Verification

Run `python -m unittest discover -s tests -v`. The tests cover signed two-site scattering, frame translation, charge conservation, deuterium, mean subtraction, filter centring, detector slices and projections, curvature, empty bins, angular and powder means, single-frame loading, both contrasts on the example XTC and reloading old and new volumes. To regenerate the example, run `python examples/make_layers.py`.

## References

- [NIST coherent scattering lengths](https://www.ncnr.nist.gov/resources/n-lengths/list.html)
- [IUCr definition of the Cromer–Mann model](https://dictionary.iucr.org/Cromer%E2%80%93Mann_coefficients) and [Gemmi scattering tables](https://gemmi.readthedocs.io/en/latest/scattering.html)
- [Majumdar, Müller and Busch, calculation of scattering from atomistic MD](https://doi.org/10.3390/ijms25031547), for discussion of finite simulation boxes
- [Small-angle detector geometry and Fourier sampling](https://journals.iucr.org/j/issues/2026/03/00/jl5133/index.html)
