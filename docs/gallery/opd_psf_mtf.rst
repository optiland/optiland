.. _gallery_opd_psf_mtf:

OPD, PSF, and MTF
=================

The wave-optics side of image quality: the optical path difference (OPD), the point
spread function (PSF) and the modulation transfer function (MTF).

**Which method?** The FFT methods are fast and are the usual choice. The
matrix-multiply DFT (MM DFT) gives the same kind of result on an image grid that you
choose. The Huygens-Fresnel methods sum a wavelet from every pupil point directly.
They are slower, but do not rely on the approximations behind the FFT. The vectorial versions
include polarization. The geometric MTF ignores diffraction, so use it only when the
lens is far from the diffraction limit. :doc:`../examples/Tutorial_2d_OPD_PSF_and_MTF_Calculations`
introduces all of these step by step.

Optical Path Difference (OPD)
------------------------------

.. nbgallery::
    wavefront/opd_fan
    wavefront/opd_map
    wavefront/zernike_decomposition
    wavefront/wavefront_strategies

Point Spread Function (PSF)
---------------------------

.. nbgallery::
    wavefront/fft_psf_2d
    wavefront/fft_psf_3d
    wavefront/fft_vectorial_psf_2d
    wavefront/fft_vectorial_psf_3d
    wavefront/mmdft_psf_2d
    wavefront/mmdft_psf_3d
    wavefront/huygens_psf_2d
    wavefront/huygens_psf_3d
    wavefront/vectorial_huygens_psf_2d
    wavefront/vectorial_huygens_psf_3d

Modulation Transfer Function (MTF)
----------------------------------

.. nbgallery::
    wavefront/mtf_geometric
    wavefront/mtf_fft
    wavefront/vectorial_fft_mtf
    wavefront/mtf_huygens
    wavefront/vectorial_huygens_mtf
    wavefront/mtf_vs_field
    wavefront/through_focus_mtf
    wavefront/sampled_mtf
