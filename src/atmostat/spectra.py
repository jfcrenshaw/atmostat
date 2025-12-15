"""Turbulence spectrum classes."""

import numpy as np
from scipy.special import kv, gamma


class Spectrum:
    """Base class for turbulence spectra."""

    def spectrum(self, f: float | np.ndarray, *args, **kwargs) -> float | np.ndarray:
        """Compute the power spectrum at spatial frequency f."""
        raise NotImplementedError

    def correlation(self, r: float | np.ndarray, *args, **kwargs) -> float | np.ndarray:
        """Compute the correlation function at separation r."""
        raise NotImplementedError

    def structure(self, r: float | np.ndarray, *args, **kwargs) -> float | np.ndarray:
        """Compute the structure function at separation r."""
        raise NotImplementedError

    def generate_phase_screen(
        self,
        size: float,
        dx: float,
        t_exp: float = 0,
        v_wind: float = 0,
        theta_wind: float = 0,
        seed: int | None = None,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate a random phase screen based on the spectrum.

        Parameters
        ----------
        size : float
            Physical size of the phase screen in meters (size x size).
        dx : float
            Spatial resolution (m).
        t_exp : float, optional
            Exposure time (s). Only matters if v_wind is non-zero.
            Default is 0 (instantaneous).
        v_wind : float, optional
            Wind speed (m/s). Default is 0.
        theta_wind : float, optional
            Wind direction, measured counterclockwise from the x-axis (degrees).
            Default is 0.
        seed : int or None, optional
            Random seed for reproducibility. Default is None.
        **kwargs : dict
            Additional parameters for the spectrum (e.g., L0, Cn2).

        Returns
        -------
        ndarray
            Generated phase screen.
        """
        # Create spatial grid
        x = np.arange(-size / 2, size / 2, dx)
        X, Y = np.meshgrid(x, x)

        # Create frequency grid
        n_pixels = len(x)
        fx = np.fft.fftfreq(n_pixels, d=dx)
        fy = np.fft.fftfreq(n_pixels, d=dx)
        FX, FY = np.meshgrid(fx, fy)
        F = np.sqrt(FX**2 + FY**2)
        self.FX = FX
        self.FY = FY

        # Calculate refraction index spectrum
        S = self.spectrum(F, **kwargs)

        # Generate random phase screen in Fourier space
        rng = np.random.default_rng(seed)
        random_phases = rng.normal(size=(n_pixels, n_pixels)).astype(np.complex128)
        random_phases += 1j * rng.normal(size=(n_pixels, n_pixels))
        phase_screen_ft = np.sqrt(S) * random_phases

        # Apply window function for wind
        # (in Fourier space this is a sinc function)
        if v_wind != 0:
            theta = -np.deg2rad(theta_wind)
            FX_rot = FX * np.cos(theta) + FY * np.sin(theta)
            width = t_exp * v_wind
            phase_screen_ft *= np.sinc(FX_rot * width)

        # Inverse FFT to get phase screen in spatial domain
        phase_screen = np.fft.ifft2(phase_screen_ft).real

        return X, Y, phase_screen


class VonKarman(Spectrum):
    """von Karman turbulence spectrum."""

    @staticmethod
    def spectrum(
        f: float | np.ndarray, L0: float, Cn2: float = 1
    ) -> float | np.ndarray:
        """Compute the von Karman spectrum at spatial frequency f.

        This is the power spectrum of *refractive index* fluctuations.

        Parameters
        ----------
        f : float or ndarray
            Spatial frequency (1/m).
        L0 : float
            Outer scale (m).
        Cn2 : float, optional
            Refractive index structure parameter (m^(-2/3)).
            Default is 1.

        Returns
        -------
        float or ndarray
            Spectrum value at frequency f.
        """
        coeff = -gamma(11 / 6) / (2 * np.pi ** (13 / 6) * gamma(-1 / 3))
        return coeff * Cn2 * (f**2 + 1 / L0**2) ** (-11 / 6)

    @staticmethod
    def correlation(
        r: float | np.ndarray, L0: float, Cn2: float = 1
    ) -> float | np.ndarray:
        """Compute the von Karman correlation function at separation r.

        This is the correlation of *refractive index* fluctuations.

        Parameters
        ----------
        r : float or ndarray
            Spatial separation (m).
        L0 : float
            Outer scale (m).
        Cn2 : float, optional
            Refractive index structure parameter (m^(-2/3)).
            Default is 1.

        Returns
        -------
        float or ndarray
            Correlation value at separation r.
        """
        coeff = -(2 ** (5 / 6)) * np.sqrt(np.pi) / gamma(-1 / 3)
        x = 2 * np.pi * r / L0
        return coeff * Cn2 * r ** (5 / 3) * x ** (-5 / 6) * kv(5 / 6, x)

    def structure(
        self, r: float | np.ndarray, L0: float, Cn2: float = 1
    ) -> float | np.ndarray:
        """Compute the von Karman structure function at separation r.

        This is the structure function of *refractive index* fluctuations.

        Parameters
        ----------
        r : float or ndarray
            Spatial separation (m).
        L0 : float
            Outer scale (m).
        Cn2 : float, optional
            Refractive index structure parameter (m^(-2/3)).
            Default is 1.

        Returns
        -------
        float or ndarray
            Structure function value at separation r.
        """
        return 2 * (self.correlation(0, L0, Cn2) - self.correlation(r, L0, Cn2))


class Kolmogorov(Spectrum):

    @staticmethod
    def spectrum(f: float | np.ndarray, Cn2: float = 1) -> float | np.ndarray:
        """Compute the Kolmogorov spectrum at spatial frequency f.

        This is the power spectrum of *refractive index* fluctuations.

        Parameters
        ----------
        f : float or ndarray
            Spatial frequency (1/m).
        Cn2 : float, optional
            Refractive index structure parameter (m^(-2/3)).
            Default is 1.

        Returns
        -------
        float or ndarray
            Spectrum value at frequency f.
        """
        coeff = -gamma(11 / 6) / (2 * np.pi ** (13 / 6) * gamma(-1 / 3))
        return coeff * Cn2 * f**2 ** (-11 / 3)

    @staticmethod
    def correlation(r: float | np.ndarray, Cn2: float = 1) -> float | np.ndarray:
        """Compute the Kolmogorov correlation function at separation r.

        This is the correlation of *refractive index* fluctuations.

        Parameters
        ----------
        r : float or ndarray
            Spatial separation (m).
        Cn2 : float, optional
            Refractive index structure parameter (m^(-2/3)).
            Default is 1.

        Returns
        -------
        float or ndarray
            Correlation value at separation r.
        """
        return np.inf * r

    @staticmethod
    def structure(r: float | np.ndarray, Cn2: float = 1) -> float | np.ndarray:
        """Compute the Kolmogorov structure function at separation r.

        This is the structure function of *refractive index* fluctuations.

        Parameters
        ----------
        r : float or ndarray
            Spatial separation (m).
        Cn2 : float, optional
            Refractive index structure parameter (m^(-2/3)).
            Default is 1.

        Returns
        -------
        float or ndarray
            Structure function value at separation r.
        """
        return np.sqrt(np.pi) / 2 * gamma(-5 / 6) / gamma(-1 / 3) * Cn2 * r ** (5 / 3)
