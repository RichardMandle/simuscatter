"""Numerical checks with known signals, independent of any experimental file."""
import contextlib
from pathlib import Path
import tempfile
import unittest
import warnings

import mdtraj as md
import numpy as np
from numpy.testing import assert_allclose

from simuscatter.cli import initialize, main
from simuscatter.density import get_atom_information
from simuscatter.fourier import (Volume, compute_3d_sf, hamming_window, load_volume,
                                 prepare_for_fft)
from simuscatter.integration import (compute_radial_profile, compute_azimuthal_profile,
                                     powder_profile)
from simuscatter.processing import detector_plane, _apply_symmetry
from simuscatter.trajectory import (PreparedTrajectory, load_and_process_traj,
                                    rotation_matrix_from_vectors)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples"
TABLE = ROOT / "simuscatter" / "data" / "gaussian_widths_pm.txt"


def options(*flags):
    return initialize().parse_args(["-traj", str(EXAMPLE/"layers.gro"), "-q", *flags])


def synthetic(n=11):
    axes = tuple(np.arange(m, dtype=float) - m//2 for m in (n, n, n))
    return Volume(np.ones((n, n, n)), axes, np.eye(3), {})


def simple_pair():
    top = md.Topology()
    residue = top.add_residue("PAIR", top.add_chain())
    top.add_atom("H1", md.element.hydrogen, residue)
    top.add_atom("C2", md.element.carbon, residue)
    # Two translated copies can cancel in mean amplitude at qx=pi.
    xyz = np.array([[[0., 0., 0.], [.5, 0., 0.]], [[1., 0., 0.], [1.5, 0., 0.]]],
                   dtype=np.float32)
    return PreparedTrajectory(xyz, top, np.array([2., 2., 2.]), np.eye(3), range(2))


class FourierTests(unittest.TestCase):
    def test_signed_neutron_amplitudes_and_translation(self):
        tr = simple_pair()
        model = get_atom_information(tr.topology, "sans", quiet=True)
        args = options("-vox", ".125", "-pad", "0", "-win", "--keep-mean")
        grid, vol = compute_3d_sf(tr, model, args)
        self.assertAlmostEqual(float(grid.sum()), 6.646 - 3.739, places=5)
        q = vol.axes[0]
        expected = abs(-3.739 + 6.646 * np.exp(-.5j*q))**2
        assert_allclose(vol.sf[:, 8, 8], expected, rtol=2e-6)
        args.subtract_mean = True
        _, contrast = compute_3d_sf(tr, model, args)
        self.assertEqual(contrast.sf[8, 8, 8], 0)
        expected[8] = 0
        assert_allclose(contrast.sf[:, 8, 8], expected, rtol=2e-6)

    def test_gaussian_integrates_to_electron_count_at_cell_face(self):
        tr = simple_pair()
        tr.xyz[0, 0] = [-.012, 1.997, .827]
        model = get_atom_information(tr.topology, "saxs", TABLE, quiet=True)
        grid = np.zeros((31, 33, 35), np.float32)
        step = tr.lengths / grid.shape
        kernels = model.prepare(step, 3)
        for xyz in tr.xyz:
            model.deposit(grid, xyz, step, kernels)
            self.assertAlmostEqual(grid.sum(dtype=float), 7., places=5)
        _, vol = compute_3d_sf(tr, model, options("-vox",".125","-pad","0","-win","--keep-mean"))
        self.assertAlmostEqual(float(vol.sf[8, 8, 8]), 49., places=4)

    def test_deuterium_changes_only_neutron_weight(self):
        tr = simple_pair()
        tr.topology.atom(0).name = "D9"
        for mode, table, expected in (("saxs", TABLE, 1.), ("sans", None, 6.671)):
            model = get_atom_information(tr.topology, mode, table, quiet=True)
            self.assertEqual(model.weights[0], expected)

    def test_mean_removed_before_padding_with_hamming(self):
        grid = np.arange(7*8*9, dtype=np.float32).reshape(7,8,9)**2
        w = hamming_window(grid.shape)
        buf = np.empty_like(grid)
        prepare_for_fft(grid, buf, w, w.sum(dtype=float), True)
        self.assertLess(abs(buf.sum(dtype=float)), 1e-6 * np.abs(buf).sum())
        grid.fill(2.)
        prepare_for_fft(grid, buf, w, w.sum(dtype=float), True)
        assert_allclose(buf, 0., atol=1e-7)

    def test_one_frame_gro_and_end_sentinel(self):
        tr = load_and_process_traj(options())
        self.assertEqual(len(tr.xyz), 1)
        self.assertEqual(tr.xyz.shape[1], 1152)
        assert_allclose(tr.rotation @ tr.rotation.T, np.eye(3), atol=1e-7)
        self.assertGreater(tr.rotation[1, 1], .99)

    def test_both_contrasts_recover_layer_repeat_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp)/"bulk")
            main(["--mode","both","-top",str(EXAMPLE/"layers.gro"),
                  "-traj",str(EXAMPLE/"layers.xtc"),"-b","1","-s","3","-e","-1",
                  "--align","none","-pad","0","-win","-vox","0.14","-qmax","5",
                  "--planes","yz","-save","--no-plots","-q","-o",prefix,
                  "--radii",str(TABLE)])
            for mode in ("saxs", "sans"):
                vol = load_volume(prefix+"_"+mode, mode)
                self.assertEqual(vol.metadata["frames"], 3)
                qx, qy, qz = vol.axes
                ray = vol.sf[len(qx)//2, :, len(qz)//2]
                region = (qy > 1.5) & (qy < 3.)
                peak = qy[region][np.argmax(ray[region])]
                self.assertAlmostEqual(peak, 2*np.pi/2.8, places=5)
            for path in Path(tmp).glob("*density.npz"):
                path.unlink()
            main(["--mode","both","-rld",prefix,"--planes","yz","-plt","-qmax","5",
                  "-qmin",".5","-qmin_filt","1.8","-qmax_filt","3.2",
                  "-int","-pts","51","-o",prefix+"2","--no-plots","-q"])
            for mode in ("saxs", "sans"):
                with np.load(prefix+"2_"+mode+"_yz.npz") as z:
                    self.assertTrue(np.isnan(z["intensity"][z["q"]<1.8]).all())
                    self.assertTrue(np.isfinite(z["intensity"][25+11,25]))
                self.assertTrue(Path(prefix+"2_"+mode+"_yz_integrated.csv").is_file())

    def test_legacy_sf_without_density_or_metadata(self):
        v = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp)/"old")
            np.savez(prefix+"_sf.npz", sf=v.sf, qx=v.axes[0], qy=v.axes[1], qz=v.axes[2])
            with self.assertWarns(UserWarning):
                old = load_volume(prefix, "sans")
            assert_allclose(old.sf, v.sf)
            assert_allclose(old.rotation, np.eye(3))


class DetectorTests(unittest.TestCase):
    def test_beamstop_and_filters_keep_axial_reflections_even_and_odd(self):
        for n in (10, 11):
            v = synthetic(n)
            v.sf[n//2, n//2+2, n//2] = 37.
            a = options("-qmax","4","-qmin",".4","-qmin_filt","1.5","-qmax_filt","2.5")
            det = detector_plane(v, "yz", a)
            self.assertEqual(det.intensity[6,4], 37.)
            self.assertTrue(np.isnan(det.intensity[4,4]))
            self.assertTrue(np.isnan(det.intensity[4,7]))
            self.assertEqual(np.sum(v.sf == 37), 1)
            a.qmin_filt = a.qmax_filt = None
            det = detector_plane(v, "yz", a)
            self.assertEqual(np.isnan(det.intensity).sum(), 1)
            self.assertEqual(det.intensity[6,4], 37.)

    def test_an_off_plane_peak_has_different_projection_and_slice(self):
        v = synthetic()
        v.sf[6,7,5] = 101.
        a = options("-qmax","4","-qmin","0")
        self.assertEqual(detector_plane(v,"yz",a).intensity[6,4], 1.)
        a.thickness = 2.
        self.assertAlmostEqual(detector_plane(v,"yz",a).intensity[6,4], 26.)
        a.thickness, a.view = 0., "projection"
        assert_allclose(detector_plane(v,"yz",a).intensity, v.sf.sum(0)[1:-1,1:-1])

    def test_ewald_curvature_and_true_radius(self):
        v = synthetic()
        v.sf[:] = 10 + v.axes[0][:,None,None]
        a = options("-qmax","4","-qmin","0","--view","ewald","--wavelength",str(2*np.pi/5))
        det = detector_plane(v, "yz", a)
        self.assertAlmostEqual(det.intensity[7,4], 9.)
        self.assertAlmostEqual(det.q[7,4], np.sqrt(10.))
        self.assertTrue(np.isnan(det.intensity[0,0]))

    def test_rotation_places_cell_peak_on_lab_axis(self):
        v = synthetic()
        v.sf[7,5,5] = 13.
        v.rotation = rotation_matrix_from_vectors([1.,0.,0.],[0.,1.,0.])
        det = detector_plane(v,"yz",options("-qmax","4"))
        self.assertEqual(det.intensity[6,4], 13.)
        for sign in (1, -1):
            r = rotation_matrix_from_vectors([1.,0.,0.],[sign,0.,0.])
            assert_allclose(r @ [1.,0.,0.],[sign,0.,0.])
            self.assertAlmostEqual(np.linalg.det(r), 1.)

    def test_empty_bins_and_true_zeros_are_distinct(self):
        d = detector_plane(synthetic(),"xy",options("-qmax","4","-qmin","0"))
        d.intensity[4,4] = 0.
        p = compute_radial_profile(d,0.,4.,bins=360)
        self.assertGreater((p.counts == 0).sum(), 300)
        self.assertTrue(np.isnan(p.mean[p.counts == 0]).all())
        self.assertEqual(p.counts[0],1)
        self.assertEqual(p.mean[0],0.)
        assert_allclose(p.mean[(p.counts > 0) & (p.centers > .1)], 1.)
        self.assertEqual(p.counts.sum(), np.sum(d.q <= 4))

    def test_sector_and_azimuth_use_displayed_axes(self):
        d = detector_plane(synthetic(),"yz",options("-qmax","4","-qmin",".2"))
        d.intensity[6,4] = d.intensity[2,4] = 100.
        vertical = compute_radial_profile(d,1.5,2.5,bins=1,sector=(90,5))
        horizontal = compute_radial_profile(d,1.5,2.5,bins=1,sector=(0,5))
        self.assertEqual(vertical.mean[0], 100.)
        self.assertEqual(horizontal.mean[0], 1.)
        a = compute_azimuthal_profile(d,1.9,2.1,bins=4)
        assert_allclose(a.mean,[1,100,1,100])

    def test_uniform_intensity_no_symmetry_gain_or_blur_mask_bias(self):
        args = options("-qmin","1","-qmax","4","--resolution",".5","-int","-pts","81")
        d = detector_plane(synthetic(),"xy",args)
        sym = _apply_symmetry(d.intensity,True)
        assert_allclose(sym[np.isfinite(sym)], 1.)
        self.assertTrue(np.isnan(sym[d.q<1]).all())
        args.bins = 150
        p = powder_profile(synthetic(), args)
        assert_allclose(p.mean[p.counts>0], 1.)
        self.assertTrue(np.isnan(p.mean[p.counts==0]).all())


if __name__ == "__main__":
    unittest.main()
