from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Generic, Iterable, Iterator, Optional, TypeVar

import torch
from torch import Tensor

from ..io.cell import CellParams
from ..peakfinding.peaks import PeakResult
from .forward import detector_to_q, q_to_detector
from .integrate import (
    A_INV_TO_NM_INV,
    annulus_for_disk,
    disk_overlap_counts,
    falloff_resolution_limit,
    integrate_rings,
    radius_by_shell,
    ring_sums,
    spot_enrichment,
    unexplained_signal_p,
)
from .lattice import cell_to_B
from .predict import PredictedReflections, _hkl_box, detector_q_max, predict_reflections
from ..steps._ragged import Ragged
from ..steps.cap_peaks import cap_frames
from ..steps.cell_check import STEP as cell_check_step
from ..steps.cell_check import Params as CellCheckParams
from ..steps.refine_cells import STEP as refine_cells_step
from ..steps.refine_cells import Params as RefineCellsParams
from ..steps.refine_cells import dofs_of
from ..steps.first_pass import STEP as first_pass_step
from ..steps.rank import STEP as rank_step
from ..steps.rank import Params as RankParams
from ..steps.select_seed_peaks import STEP as select_seed_peaks_step
from ..steps.select_seed_peaks import Params as SelectSeedPeaksParams
from ..steps.take import STEP as take_step
from ..steps.take import Params as TakeParams
from .candidates import pad_index
from .refine import CELL_ROUNDS, RefineResult, refine_multiframe_known_B
from .rocking import MOSAICITY_MIN_PEAKS, estimate_mosaicity
from ..steps.integrate import STEP as integrate_step
from ..steps.integrate import Params as IntegrateParams
from ..steps.predict import STEP as predict_step
from ..steps.predict import Params as PredictParams
from ..steps.seed import STEP as seed_step
from ..steps.seed import Params as SeedParams
from ..steps.seed import count as seed_count
from .seed import sphere_seed_candidates

MIN_PEAKS_TO_INDEX = 5
# Element type of an IndexStream: one lattice, or one frame carrying several.
_ResultT = TypeVar("_ResultT", "IndexResult", "FrameIndexResult")
# Peeling: same-lattice tolerance (relative Frobenius, any setting), min peaks per side
DUPLICATE_LATTICE_TOL = 0.02
MIN_PEAKS_PER_LATTICE = 6
# (disk, annulus inner, outer) px for a few-pixel spot, when calibrate() did not run
FALLBACK_RADII = (3.0, 4.0, 7.36)


# px within which a found peak explains a prediction, for the enrichment test only
EXPLAINED_RADIUS_PX = 5.0


@dataclass
class IndexStats:
    """Running funnel tallies over an index stream.

    Attributes
    ----------
    frames : int
        Frames (peak results) seen.
    hits : int
        Frames with at least ``MIN_PEAKS_TO_INDEX`` peaks (indexing attempted).
    indexed : int
        Frames that yielded at least one accepted solution.
    crystals : int
        Accepted lattices over all frames; exceeds ``indexed`` once
        ``SeedConfig.max_lattices`` is above one.
    steps : dict
        The pipeline steps' counters over the stream: calls and items per step
        and backend, and every fallback (:func:`probixi.steps.counters`). Set
        when the stream ends.
    """

    frames: int = 0
    hits: int = 0
    indexed: int = 0
    crystals: int = 0
    steps: dict = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        """Hits per frame seen (0 when no frames)."""
        return self.hits / self.frames if self.frames else 0.0

    @property
    def index_rate_of_hits(self) -> float:
        """Indexed frames per hit (0 when no hits)."""
        return self.indexed / self.hits if self.hits else 0.0


@dataclass
class IndexResult:
    """Indexing solution for one crystal in a frame.

    Attributes
    ----------
    frame_index : int
        Index of the source frame.
    n_peaks : int
        Number of peaks fed to the indexer.
    n_indexed : int
        Number of peaks explained by the solution.
    rmsd : float
        Root-mean-square q residual over indexed peaks (A^-1).
    A : Tensor
        (3, 3) reciprocal-to-lab matrix, ``A = U @ B``.
    U : Tensor
        (3, 3) crystal orientation (rotation).
    B : Tensor
        (3, 3) cell-only reciprocal basis.
    cell : CellParams
        Unit cell recovered from ``B``.
    indexed_mask : Tensor
        (N,) bool mask of which peaks were indexed.
    hkl : Tensor
        (N, 3) integer Miller indices assigned to each peak.
    positions : Tensor
        (N, 2) observed peak ``(row, col)`` positions, aligned with ``hkl``.
    intensities : Tensor
        (N,) integrated peak intensity (ADU), aligned with ``positions``.
    sigmas : Tensor
        (N,) 1-sigma uncertainty on each intensity.
    predicted_hkl : Tensor, optional
        (M, 3) Miller indices of all reflections predicted to diffract on this
        frame, or None if prediction/integration was not run.
    predicted_positions : Tensor, optional
        (M, 2) predicted detector ``(row, col)`` positions, where each
        reflection is integrated.
    predicted_intensities : Tensor, optional
        (M,) integrated intensity (ADU) per predicted reflection.
    predicted_sigmas : Tensor, optional
        (M,) 1-sigma uncertainty on each predicted intensity.
    predicted_peak : Tensor, optional
        (M,) largest background-subtracted pixel in each disk, the stream's
        ``peak`` column.
    predicted_background : Tensor, optional
        (M,) mean per-pixel background from each disk's annulus, the stream's
        ``background`` column.
    predicted_n_pixels : Tensor, optional
        (M,) pixels summed in each disk after masking and overlap ownership.
    predicted_bg_model : Tensor, optional
        (M,) noise-model background (ADU) summed over those pixels.
    predicted_bg_model_var : Tensor, optional
        (M,) variance of that sum (ADU^2) from the local-background annulus;
        zero when no local annulus is used.
    predicted_n_pixels_total : Tensor, optional
        (M,) pixels in each nominal signal disk, masked or not.
    predicted_model_var : Tensor, optional
        (M,) the noise model's variance (ADU^2) of the disk sum less
        ``predicted_bg_model`` at zero signal: the disk's pixels and the local
        term of their model background, with the neighbour correlations
        (``indexer.integrate.model_background_variance``).
    predicted_model_var_photon : Tensor, optional
        (M,) the photon part of ``predicted_model_var``.
    null_boxes : dict, optional
        The same integration at spot-free positions of this lattice's frame (the
        error model's calibration sample): ``positions`` (K, 2) and, (K,) each,
        ``excess`` (disk sum less the model background), ``model_var``,
        ``model_var_photon``, ``background_model``, ``n_pixels``, ``n_masked``.
        Every lattice of a frame holds the frame's.
    predicted_n_masked : Tensor, optional
        (M,) of those, the pixels lost to the detector mask or the frame edge.
    predicted_n_overlap : Tensor, optional
        (M,) of those, the pixels also inside another predicted disk on the
        same panel, over every lattice on the frame. The stream writer skips a
        reflection with either count above zero; the database keeps it.
    peak_background_sum : Tensor, optional
        (N,) noise-model background (ADU) summed over each detected peak's blob.
    peak_n_pixels : Tensor, optional
        (N,) pixel count of each detected peak's blob.
    peak_n_masked : Tensor, optional
        (N,) pixels of each detected peak's blob that border the mask or the
        frame edge; the stream's peak list skips a peak with any.
    adu_per_photon : float, optional
        Gain (ADU per photon) the frame was processed with.
    diffraction_limit : float, optional
        Per-crystal resolution limit (nm^-1), the more generous of the
        second-highest-resolution indexed peak and ``falloff_limit``. Written as
        ``diffraction_resolution_limit``, so partialator's ``--push-res`` acts as
        on an indexamajig stream.
    falloff_limit : float, optional
        ``|q|`` (nm^-1) where the shell-mean ``I/sigma`` of the predicted
        reflections falls to ``IntegrateConfig.resolution_isigma``.
    enrichment : float, optional
        Rate at which predicted spots land on bright pixels, over the frame's
        bright-pixel rate; near 1 for a chance lattice.
    n_bright : int, optional
        Predicted spots on above-threshold signal.
    enrich_p : float, optional
        Chance probability of the bright predicted spots or of the signal at
        unexplained predictions, whichever is larger.
        :meth:`IndexStream.enrich_gate` keeps lattices with ``enrich_p <= alpha``.
    scale : float, optional
        Per-frame relative intensity scale (background fluence over the
        calibration reference), when inferred.
    scale_sigma : float, optional
        1-sigma uncertainty on ``scale``.
    mosaicity : float, optional
        Mosaic spread (rad), fitted or the prior.
    profile_radius : float, optional
        Ewald-shell half-width (A^-1) at the resolution limit; the writers
        convert it to nm^-1.
    """

    frame_index: int
    n_peaks: int
    n_indexed: int
    rmsd: float
    A: Tensor
    U: Tensor
    B: Tensor
    cell: CellParams
    indexed_mask: Tensor
    hkl: Tensor
    positions: Tensor
    intensities: Tensor
    sigmas: Tensor
    predicted_hkl: Optional[Tensor] = None
    predicted_positions: Optional[Tensor] = None
    predicted_intensities: Optional[Tensor] = None
    predicted_sigmas: Optional[Tensor] = None
    predicted_peak: Optional[Tensor] = None
    predicted_background: Optional[Tensor] = None
    predicted_n_pixels: Optional[Tensor] = None
    predicted_bg_model: Optional[Tensor] = None
    predicted_bg_model_var: Optional[Tensor] = None
    predicted_n_pixels_total: Optional[Tensor] = None
    predicted_n_masked: Optional[Tensor] = None
    predicted_n_overlap: Optional[Tensor] = None
    predicted_model_var: Optional[Tensor] = None
    predicted_model_var_photon: Optional[Tensor] = None
    null_boxes: Optional[dict] = None
    peak_background_sum: Optional[Tensor] = None
    peak_n_pixels: Optional[Tensor] = None
    peak_n_masked: Optional[Tensor] = None
    adu_per_photon: Optional[float] = None
    diffraction_limit: Optional[float] = None
    falloff_limit: Optional[float] = None
    enrichment: Optional[float] = None
    n_bright: Optional[int] = None
    enrich_p: Optional[float] = None
    scale: Optional[float] = None
    scale_sigma: Optional[float] = None
    mosaicity: Optional[float] = None
    profile_radius: Optional[float] = None
    # Held from integration to frame-wide overlap exclusion, then cleared
    _integration_positions: Optional[Tensor] = field(
        default=None, init=False, repr=False
    )
    _integration_valid: Optional[Tensor] = field(default=None, init=False, repr=False)
    _integration_radius: Optional[Tensor] = field(default=None, init=False, repr=False)


@dataclass
class FrameIndexResult:
    """One physical image and its accepted lattices.

    Attributes
    ----------
    frame_index : int
        Absolute input index.
    crystals : list of IndexResult
        Accepted lattices in search order.
    positions, intensities : Tensor
        Detected peaks supplied to the first lattice search.
    peak_background_sum, peak_n_pixels, peak_n_masked : Tensor, optional
        Per-peak background sum (ADU), pixel count, and count of pixels
        bordering the mask, aligned with ``positions``.
    adu_per_photon : float, optional
        Gain (ADU per photon) the frame was processed with.
    """

    frame_index: int
    crystals: list[IndexResult]
    positions: Tensor
    intensities: Tensor
    peak_background_sum: Optional[Tensor] = None
    peak_n_pixels: Optional[Tensor] = None
    peak_n_masked: Optional[Tensor] = None
    adu_per_photon: Optional[float] = None

    @property
    def n_peaks(self) -> int:
        """Number of detected peaks before any lattice was removed."""
        return len(self.positions)


@dataclass
class SeedConfig:
    """Tolerances and limits for generating candidate orientations.

    Attributes
    ----------
    q_tolerance : float, optional
        Largest ``|q|`` mismatch (A^-1) for a peak to count as indexed. ``None``
        uses ``q_tolerance_fraction`` times the shortest reciprocal axis.
    q_tolerance_fraction : float
        Fraction of the smallest reciprocal spacing used when ``q_tolerance`` is None.
    max_candidates : int
        Candidate orientations carried into refinement.
    max_seed_peaks : int
        Brightest peaks used for seeding; refinement uses every peak.
    n_directions : int, optional
        Unsigned Fibonacci-sphere axes; both signs are searched. ``None`` scales
        6000 by ``(a / 55 A)**2``, at least 6000, to follow the fitness peak,
        which narrows as the a axis lengthens.
    n_spin : int
        Roll angles tried per kept direction.
    top_directions : int
        Unsigned axes kept; twice this many signed axes enter the roll stage.
    adaptive_sparse : bool
        Multiply the sphere-search counts by ``sparse_scale`` on frames with
        fewer than ``sparse_peak_threshold`` seeding peaks.
    sparse_peak_threshold : int
        Seeding-peak count below which a frame is sparse.
    max_index_peaks : int, optional
        Brightest peaks used for all of indexing, refinement included.
    rank_sigma : float, optional
        When set (A^-1), candidates are ranked by
        ``sum_i exp(-|A h_i - q_i|^2 / (2 rank_sigma^2))`` in place of the
        c-weighted inlier sum.
    max_lattices : int
        Successive lattices searched per frame.
    peel_radius : float, optional
        Residual (A^-1) below which a peak is removed before the next lattice
        search; ``None`` uses the indexing tolerance.
    sparse_scale : float
        Multiplier on the sphere-search counts on sparse frames.
    """

    q_tolerance: Optional[float] = None
    q_tolerance_fraction: float = 0.25
    max_candidates: int = 64
    max_seed_peaks: int = 80
    n_directions: Optional[int] = None
    n_spin: int = 120
    top_directions: int = 32
    adaptive_sparse: bool = True
    sparse_peak_threshold: int = 30
    sparse_scale: float = 2.0
    max_index_peaks: Optional[int] = None
    rank_sigma: Optional[float] = None
    max_lattices: int = 1
    peel_radius: Optional[float] = None

    def __post_init__(self) -> None:
        if self.max_lattices < 1:
            raise ValueError("max_lattices must be positive")
        if (
            self.max_index_peaks is not None
            and self.max_index_peaks < MIN_PEAKS_PER_LATTICE
        ):
            raise ValueError(
                f"max_index_peaks must be at least {MIN_PEAKS_PER_LATTICE}"
            )
        for name in ("rank_sigma", "peel_radius"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")


@dataclass
class RefineConfig:
    """Settings for the orientation and cell refinement.

    Attributes
    ----------
    lr : float
        Adam learning rate on the axis-angle perturbation.
    max_iters : int
        Adam steps.
    reassign_every : int
        Steps between reassignments of peak hkl and inliers.
    min_indexed : int
        Fewest indexed peaks a candidate needs to be accepted.
    cell : bool
        Refine the winning candidate's rotation and the cell parameters its
        lattice type leaves free by Levenberg-Marquardt.
    cell_iters : int
        Levenberg-Marquardt steps per round; two rounds, with hkl reassigned
        between them.
    cell_batch : int
        Candidates per frame refined and checked together. The first that
        passes, in rank order, is taken; the next ``cell_batch`` are tried
        only for frames still without one (one host sync per such chunk).
        On 1000 frames each of bR and PAL the first eligible candidate passed
        in every frame that had one, since seeding builds the candidates from
        the target cell, so one is enough.
    """

    lr: float = 1e-3
    max_iters: int = 200
    reassign_every: int = 10
    min_indexed: int = 6
    cell: bool = True
    cell_iters: int = 8
    cell_batch: int = 1


@dataclass(frozen=True)
class IntegrateConfig:
    """Settings for predicting and integrating reflections after indexing.

    Attributes
    ----------
    enabled : bool
        Predict and integrate the full lattice. When off, the stream lists only
        the indexed peaks.
    partiality_threshold : float
        Floor on the tolerance on the excitation error ``|S| - 1``; the rocking
        model sets the tolerance above it.
    mosaicity_from_data : bool
        Fit each crystal's mosaicity to the radial Ewald offsets of its indexed
        reflections. When off, every crystal uses ``mosaicity_deg``.
    mosaicity_deg : float
        Mosaic spread (deg) when the fit is off or has fewer than eight
        reflections.
    mosaicity_min_deg, mosaicity_max_deg : float
        Bounds on the fitted mosaicity (deg).
    bandwidth : float
        Beam bandwidth ``dlambda / lambda``, which adds a ``|q|^2`` term to the
        rocking width: about 1e-4 at a synchrotron, 2e-3 for SASE. ``0`` leaves
        it to the mosaicity fit.
    predict_sigma : float
        Rocking half-widths ``rho(|q|)`` to predict out to; the tolerance on
        ``|S| - 1`` is ``wavelength * predict_sigma * rho(|q|)``.
    domain_size_recip : float
        Constant (domain-size) term of the rocking width (A^-1).
    resolution_isigma : float
        Shell-mean ``I/sigma`` that defines ``IndexResult.falloff_limit``.
    resolution_nbins : int
        Equal-count shells in the falloff scan.
    resolution_min_refl : int
        Fewest measured reflections for a falloff estimate.
    adu_per_photon : float, optional
        Gain for the shot-noise term of ``sigma(I)``. ``None`` takes the
        measured photon-transfer gain, else the geometry's
        ``adu_per_eV * photon_energy``, else 1.
    aperture : {"snr", "flux", "auto"}
        Signal-disk radius. ``"snr"`` maximises the background-limited
        signal-to-noise of the disk sum. ``"flux"`` is where the spot profile
        falls to 2% of its centre. ``"auto"`` keeps ``"snr"`` unless, on the
        calibration peaks, its captured fraction trends with resolution
        differently between crystals and the ``"flux"`` disk costs less noise
        than that spread.
    aperture_tolerance : float
        ``"auto"`` only: between-crystal spread of the captured fraction above
        which ``"flux"`` is considered.
    shell_disk : bool
        Grow the signal disk with resolution, from the profiles stacked around
        the predicted positions of the calibration lattices. False integrates
        every reflection with one disk. A stream header states one disk, so a
        stream needs False for its header to describe every reflection.
    radii : tuple of float, optional
        ``(disk, annulus_in, annulus_out)`` in pixels, in place of the radii
        measured at calibration. Use it to give every part of a split run the
        same disk.
    null_boxes : int
        Spot-free positions per integrated frame integrated as the reflections
        are, with a radius and disk of the nearest prediction: the sample on which
        the error model calibrates ``err_a`` and ``err_b`` (``io.errmodel``). 0
        disables them.
    """

    enabled: bool = True
    partiality_threshold: float = 0.0005
    mosaicity_from_data: bool = True
    mosaicity_deg: float = 0.1
    mosaicity_min_deg: float = 0.02
    mosaicity_max_deg: float = 0.8
    bandwidth: float = 0.0
    predict_sigma: float = 1.5
    domain_size_recip: float = 5.0e-5
    resolution_isigma: float = 0.5
    resolution_nbins: int = 10
    resolution_min_refl: int = 40
    adu_per_photon: Optional[float] = None
    aperture: str = "auto"
    aperture_tolerance: float = 0.02
    shell_disk: bool = True
    radii: Optional[tuple[float, float, float]] = None
    null_boxes: int = 32


@dataclass
class CellMatchConfig:
    """Tolerances for accepting a recovered cell as matching the target.

    Attributes
    ----------
    edge_tolerance : float
        Largest fractional difference on sorted cell edges.
    angle_tolerance_deg : float
        Largest absolute difference (deg) on sorted cell angles.
    """

    edge_tolerance: float = 0.05
    angle_tolerance_deg: float = 3.0

    @property
    def angle_tolerance_rad(self) -> float:
        """``angle_tolerance_deg`` in radians."""
        return math.radians(self.angle_tolerance_deg)


class IndexStream(Generic[_ResultT]):
    """Lazy, single-use stream of :class:`IndexResult`.

    Returned by :meth:`Indexer.index_stream`. ``map``, ``filter``, and ``tap``
    compose lazily and keep the stream type; ``collect``, ``to_stream``,
    ``to_db``, ``count``, and ``for_each`` drain it. :class:`FrameIndexStream`
    yields one :class:`FrameIndexResult` per frame instead. Every composed
    stream shares one :class:`IndexStats`, updated as frames are drawn.
    """

    def __init__(self, source: Iterable[_ResultT], stats: Optional[IndexStats] = None):
        self._source: Iterator[_ResultT] = iter(source)
        self.stats = stats if stats is not None else IndexStats()

    def map(self, fn: Callable[[_ResultT], _ResultT]) -> "IndexStream[_ResultT]":
        """Apply ``fn`` to each element lazily."""
        return type(self)((fn(r) for r in self._source), stats=self.stats)

    def filter(self, predicate: Callable[[_ResultT], bool]) -> "IndexStream[_ResultT]":
        """Keep the elements for which ``predicate`` is true, lazily."""
        return type(self)((r for r in self._source if predicate(r)), stats=self.stats)

    def tap(self, fn: Callable[[_ResultT], None]) -> "IndexStream[_ResultT]":
        """Call ``fn`` on each element as it passes, lazily."""

        def _gen() -> Iterator[_ResultT]:
            for r in self._source:
                fn(r)
                yield r

        return type(self)(_gen(), stats=self.stats)

    def enrich_gate(self, alpha: float = 1e-3) -> "IndexStream[_ResultT]":
        """Drop solutions whose predicted spots are not backed by image signal.

        Parameters
        ----------
        alpha : float, default 1e-3
            Largest ``enrich_p`` kept, a per-lattice false-positive rate.

        Returns
        -------
        IndexStream
            Filtered stream.
        """
        return self.filter(lambda r: r.enrich_p is not None and r.enrich_p <= alpha)

    def to_stream(self, writer: Callable[[_ResultT], None]) -> int:
        """Drain the stream into ``writer``, such as a :class:`DataOffloader`.

        Returns
        -------
        int
            Elements written.
        """
        n = 0
        for r in self._source:
            writer(r)
            n += 1
        return n

    def to_db(
        self,
        path,
        *,
        geometry: dict,
        cell: Optional[CellParams] = None,
        geometry_file=None,
        files: Optional[dict] = None,
        panel: str = "0",
    ) -> int:
        """Drain the stream into a DuckDB database at ``path``.

        Wraps :class:`~probixi.io.db.DuckDBOffloader`, which writes the
        ``geometry``, ``panels``, and ``cell`` tables, then every result.

        Parameters
        ----------
        path : str or Path
            Destination ``.duckdb`` file, overwritten if present.
        geometry : dict
            Indexer geometry (``beam_center``, ``clen``, ...).
        cell : CellParams, optional
            Target unit cell for the ``cell`` table.
        geometry_file : str or Path, optional
            Geometry file stored verbatim.
        files : dict, optional
            Loader file map, used to add ``frames`` rows for frames that never
            reached the indexer.
        panel : str, default "0"
            Panel name for peaks and reflections outside every panel.

        Returns
        -------
        int
            Elements written.
        """
        from ..io.db import DuckDBOffloader

        with DuckDBOffloader(
            path,
            geometry=geometry,
            cell=cell,
            geometry_file=geometry_file,
            files=files,
            panel=panel,
        ) as off:
            return self.to_stream(off)

    def collect(self) -> list[_ResultT]:
        """Drain the stream into a list."""
        return list(self._source)

    def count(self) -> int:
        """Drain the stream and return the number of elements."""
        return sum(1 for _ in self._source)

    def for_each(self, fn: Callable[[_ResultT], None]) -> None:
        """Drain the stream, calling ``fn`` on each element."""
        for r in self._source:
            fn(r)

    def __iter__(self) -> Iterator[_ResultT]:
        return self._source


class FrameIndexStream(IndexStream["FrameIndexResult"]):
    """Lazy, single-use stream of :class:`FrameIndexResult`, one per frame."""

    def flatten(self) -> IndexStream["IndexResult"]:
        """Yield each accepted lattice, keeping the shared frame statistics.

        Returns
        -------
        IndexStream
            Lattices in input order.
        """
        return IndexStream(
            (r for frame in self for r in frame.crystals), stats=self.stats
        )

    def enrich_gate(self, alpha: float = 1e-3) -> "IndexStream[FrameIndexResult]":
        """Unsupported; pass ``enrich_alpha`` to :meth:`Indexer.index_frame_stream`.

        Parameters
        ----------
        alpha : float, default 1e-3
            Ignored.

        Raises
        ------
        ValueError
            Always. Overlap exclusion has already run, and dropping a lattice
            now cannot restore the reflections its disks excluded from the
            lattices kept.
        """
        raise ValueError(
            "pass enrich_alpha to index_frame_stream before overlap exclusion"
        )


def _same_lattice(A: Tensor, B: Tensor) -> bool:
    # same points in any setting: B ~ A @ T with T integral and unimodular
    A, B = A.double(), B.double()
    T = torch.linalg.solve(A, B).round()
    if round(abs(float(torch.linalg.det(T)))) != 1:
        return False
    return float((A @ T - B).norm() / A.norm()) < DUPLICATE_LATTICE_TOL


class Indexer:
    """Recover crystal orientations of a known cell from detector peaks.

    Parameters
    ----------
    geometry : dict
        Detector geometry with ``beam_center`` (row, col px), ``clen`` (m),
        ``pixel_size`` (m), and ``wavelength`` (A).
    target_cell : CellParams
        Unit cell that accepted lattices must match.
    seed : SeedConfig, optional
        Orientation-search settings.
    refine : RefineConfig, optional
        Refinement settings.
    cell_match : CellMatchConfig, optional
        Cell-acceptance tolerances.
    integrate : IntegrateConfig, optional
        Prediction and integration settings.
    device : torch.device, optional
        Device for all tensors.
    """

    # integration's noise terms (see __init__), here too for indexers pickled before them
    _var_scale2: float = 1.0
    _pixel_rho: tuple = ()
    _read_map: Optional[Tensor] = None
    _local_coef: Optional[Tensor] = None
    _local_mask: Optional[Tensor] = None
    _local_radii: tuple = (4, 9)

    def __init__(
        self,
        geometry: dict,
        target_cell: CellParams,
        seed: Optional[SeedConfig] = None,
        refine: Optional[RefineConfig] = None,
        cell_match: Optional[CellMatchConfig] = None,
        integrate: Optional[IntegrateConfig] = None,
        device: Optional[torch.device] = None,
    ):
        required = {"beam_center", "clen", "pixel_size", "wavelength"}
        missing = required - set(geometry)
        if missing:
            raise ValueError(f"geometry missing keys: {sorted(missing)}")

        self.geometry = geometry
        self.target_cell = target_cell
        self.seed = seed or SeedConfig()
        self.refine = refine or RefineConfig()
        self.cell_match = cell_match or CellMatchConfig()
        self.integrate = integrate or IntegrateConfig()
        self.dtype = torch.float32
        self.device = device
        self._geometry_gain = geometry.get("adu_per_photon")
        self._measured_gain: Optional[float] = None
        self._bg_annulus_pixels: Optional[float] = None
        # the noise terms of integration (Probixi sets them from its noise model):
        # the factor the variance maps carry beyond the model's variance, and the
        # neighbour correlations as ((dy, dx), r) pairs
        self._var_scale2: float = 1.0
        self._pixel_rho: tuple = ()
        # the model background's terms for model_var (Probixi sets them): the read
        # variance, the local term's w / count and the pixels it averages (H, W)
        self._read_map: Optional[Tensor] = None
        self._local_coef: Optional[Tensor] = None
        self._local_mask: Optional[Tensor] = None
        self._local_radii: tuple = (4, 9)
        self._measured_radii: Optional[tuple[float, float, float]] = None
        self._resolved_aperture: Optional[str] = None
        self._q_max: Optional[float] = None
        # Per-frame wavelengths (A) by frame index; None uses the geometry's
        self.frame_wavelengths: Optional[list[float]] = None
        # learned |q|-shell disk radii, and their profile sums
        self._radius_by_q: Optional[tuple[Tensor, list[float]]] = None
        self._profile_acc: Optional[list] = None
        self.set_target_cell(target_cell)

    def _geometry_at(self, frame_index: Optional[int]) -> dict:
        wl = self.frame_wavelengths
        if wl is None or frame_index is None or not 0 <= frame_index < len(wl):
            return self.geometry
        return {**self.geometry, "wavelength": wl[frame_index]}

    def set_target_cell(self, cell: CellParams) -> None:
        """Re-centre indexing on ``cell``; absent symmetry labels keep their values."""
        prev = getattr(self, "target_cell", None)
        self.target_cell = CellParams(
            cell.a,
            cell.b,
            cell.c,
            cell.alpha,
            cell.beta,
            cell.gamma,
            lattice_type=cell.lattice_type
            or (prev.lattice_type if prev is not None else None),
            unique_axis=cell.unique_axis
            or (prev.unique_axis if prev is not None else None),
            centering=cell.centering or (prev.centering if prev is not None else None),
        )
        self.B_target = cell_to_B(
            self.target_cell, device=self.device, dtype=self.dtype
        )
        if self.seed.q_tolerance is not None:
            self.q_tolerance = float(self.seed.q_tolerance)
        else:
            min_spacing = float(torch.linalg.vector_norm(self.B_target, dim=0).min())
            self.q_tolerance = self.seed.q_tolerance_fraction * min_spacing
        self.n_directions = self.seed.n_directions or max(
            6000, round(6000 * (self.target_cell.a / 55.0) ** 2)
        )
        self._cell_dofs = dofs_of(self.target_cell)

    def _cell_matches_target(
        self, cell: CellParams, target: Optional[CellParams] = None
    ) -> bool:
        # Sorted edges and angles make the match independent of axis labelling
        tc = target or self.target_cell
        tol = self.cell_match.edge_tolerance
        angle_tol = self.cell_match.angle_tolerance_rad
        edges_obs = sorted([cell.a, cell.b, cell.c])
        edges_tgt = sorted([tc.a, tc.b, tc.c])
        if any(abs(o - t) / t > tol for o, t in zip(edges_obs, edges_tgt)):
            return False
        angles_obs = sorted([cell.alpha, cell.beta, cell.gamma])
        angles_tgt = sorted([tc.alpha, tc.beta, tc.gamma])
        return all(abs(o - t) <= angle_tol for o, t in zip(angles_obs, angles_tgt))

    @torch.no_grad()
    def lift(
        self,
        positions: Tensor,
        frame_index: Optional[int] = None,
    ) -> Tensor:
        """Lift (N, 2) ``(row, col)`` positions to q (N, 3) in A^-1."""
        return detector_to_q(
            positions.to(device=self.device, dtype=self.dtype),
            self._geometry_at(frame_index),
            dtype=self.dtype,
        )

    def index_frames(
        self,
        positions_by_frame: dict[int, Tensor],
        intensities_by_frame: Optional[dict[int, Tensor]] = None,
        sigmas_by_frame: Optional[dict[int, Tensor]] = None,
        weights_by_frame: Optional[dict[int, Tensor]] = None,
        peak_bg_by_frame: Optional[dict[int, Tensor]] = None,
        peak_npix_by_frame: Optional[dict[int, Tensor]] = None,
        peak_nmask_by_frame: Optional[dict[int, Tensor]] = None,
    ) -> dict[int, IndexResult]:
        """Index one lattice per frame, refining every frame in one batch.

        Each frame is lifted and seeded on its own; one Adam run then refines
        the candidates of all frames. Frames with fewer than four peaks are
        skipped.

        Parameters
        ----------
        positions_by_frame : dict of int -> Tensor
            Per-frame (N, 2) peak ``(row, col)`` positions.
        intensities_by_frame, sigmas_by_frame : dict of int -> Tensor, optional
            Per-peak intensities and 1-sigma uncertainties, aligned with
            ``positions_by_frame``; zeros when omitted.
        weights_by_frame : dict of int -> Tensor, optional
            Per-peak detection posteriors, which weight seeding and refinement.
        peak_bg_by_frame, peak_npix_by_frame, peak_nmask_by_frame : dict, optional
            Per-frame tensors of each peak's background sum (ADU), pixel count,
            and mask-bordering pixel count, carried onto the result for the
            writers.

        Returns
        -------
        dict of int -> IndexResult
            One entry per indexed frame.
        """
        if not positions_by_frame:
            return {}

        data = self._cap_frames(
            positions_by_frame,
            intensities_by_frame,
            sigmas_by_frame,
            weights_by_frame,
            peak_bg_by_frame,
            peak_npix_by_frame,
            peak_nmask_by_frame,
        )
        # each frame's seed peaks, then the candidates of every frame at once (the
        # step seed), one call per set of seeding settings
        staged = []
        for idx, (positions, intensities, _, weights, *_) in data.items():
            if (
                positions.ndim != 2
                or positions.shape[-1] != 2
                or positions.shape[0] < 4
            ):
                continue
            q = self.lift(positions, frame_index=idx)
            with torch.no_grad():
                keep = self._seed_keep_indices(q, intensities)
                q_seed = q if keep is None else q[keep]
                w_seed = (
                    None
                    if weights is None
                    else (weights if keep is None else weights[keep])
                )
            staged.append((int(idx), int(positions.shape[0]), q, weights, q_seed, w_seed))
        groups: dict = {}
        for k, st in enumerate(staged):
            key = (self._seed_params(int(st[4].shape[0])), st[5] is None)
            groups.setdefault(key, []).append(k)
        A_init: dict[int, Tensor] = {}
        for (params, no_weights), ks in groups.items():
            q_list = [staged[k][4] for k in ks]
            like = q_list[0]
            qr = Ragged.from_list(q_list, like=like.new_zeros(0, 3))
            wr = None if no_weights else Ragged.from_list([staged[k][5] for k in ks], like=like.new_zeros(0))
            with torch.no_grad():
                out = seed_step(qr, wr, self.B_target, params)
            for f, k in enumerate(ks):
                n = seed_count(params, int(staged[k][4].shape[0]))
                if n:
                    A_init[k] = out.A[f, :n]
        seeded: list[tuple[int, int, Tensor, Tensor, Optional[Tensor]]] = [
            (st[0], st[1], st[2], A_init[k], st[3]) for k, st in enumerate(staged) if k in A_init
        ]

        if not seeded:
            return {}

        has_weights = any(s[4] is not None for s in seeded)
        results = refine_multiframe_known_B(
            [s[3] for s in seeded],
            [s[2] for s in seeded],
            q_tolerance=self.q_tolerance,
            lr=self.refine.lr,
            max_iters=self.refine.max_iters,
            reassign_every=self.refine.reassign_every,
            min_indexed=self.refine.min_indexed,
            weights_per_frame=[s[4] for s in seeded] if has_weights else None,
        )

        frames = [
            dict(
                result=rr,
                frame_index=idx,
                n_peaks=n_peaks,
                positions=data[idx][0],
                q=q,
                intensities=data[idx][1],
                sigmas=data[idx][2],
                peak_bg=data[idx][4],
                peak_npix=data[idx][5],
                peak_nmask=data[idx][6],
            )
            for (idx, n_peaks, q, _, _), rr in zip(seeded, results)
        ]
        built = self._build_indexing_results(frames)
        return {f["frame_index"]: b for f, b in zip(frames, built) if b is not None}

    def _seed_keep_indices(
        self, q: Tensor, intensities: Optional[Tensor]
    ) -> Optional[Tensor]:
        # The brightest max_seed_peaks, or the lowest |q| without intensities
        # (the step select_seed_peaks); None where every peak is kept, which
        # the index's length tells without a sync
        out = select_seed_peaks_step(
            q, intensities, SelectSeedPeaksParams(self.seed.max_seed_peaks)
        )
        return None if out.index.shape[0] == q.shape[0] else out.index

    def _seed_params(self, n_peaks: int) -> SeedParams:
        # the step seed's settings for a frame with n_peaks seed peaks: frames with
        # few peaks widen the search (adaptive_sparse), as _seed_orientations does
        n_dir, n_spin, top_dir, top_k = (
            self.n_directions,
            self.seed.n_spin,
            self.seed.top_directions,
            self.seed.max_candidates,
        )
        if self.seed.adaptive_sparse and n_peaks < self.seed.sparse_peak_threshold:
            s = self.seed.sparse_scale
            n_dir, n_spin, top_dir, top_k = int(n_dir * s), int(n_spin * s), int(top_dir * s), int(top_k * s)
        return SeedParams(self.q_tolerance, n_dir, n_spin, top_dir, top_k)

    def _seed_orientations(
        self,
        q_seed: Tensor,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        n_dir, n_spin, top_dir, top_k = (
            self.n_directions,
            self.seed.n_spin,
            self.seed.top_directions,
            self.seed.max_candidates,
        )
        if (
            self.seed.adaptive_sparse
            and int(q_seed.shape[0]) < self.seed.sparse_peak_threshold
        ):
            s = self.seed.sparse_scale
            n_dir = int(n_dir * s)
            n_spin = int(n_spin * s)
            top_dir = int(top_dir * s)
            top_k = int(top_k * s)
        return sphere_seed_candidates(
            q_seed,
            self.B_target,
            q_tolerance=self.q_tolerance,
            n_directions=n_dir,
            n_spin=n_spin,
            top_directions=top_dir,
            top_k=top_k,
            weights=weights,
        )

    def _build_indexing_result(
        self,
        result: RefineResult,
        frame_index: int,
        n_peaks: int,
        positions: Tensor,
        intensities: Optional[Tensor] = None,
        sigmas: Optional[Tensor] = None,
        q: Optional[Tensor] = None,
        peak_bg: Optional[Tensor] = None,
        peak_npix: Optional[Tensor] = None,
        peak_nmask: Optional[Tensor] = None,
    ) -> Optional[IndexResult]:
        # One frame through _build_indexing_results
        return self._build_indexing_results(
            [
                dict(
                    result=result,
                    frame_index=frame_index,
                    n_peaks=n_peaks,
                    positions=positions,
                    intensities=intensities,
                    sigmas=sigmas,
                    q=q,
                    peak_bg=peak_bg,
                    peak_npix=peak_npix,
                    peak_nmask=peak_nmask,
                )
            ]
        )[0]

    def _build_indexing_results(self, frames: list[dict]) -> list[Optional[IndexResult]]:
        # Each frame's best refined candidate whose cell matches the target, or None.
        # Speculate and select (docs/design/pure-cores.md): the next cell_batch
        # eligible candidates of every frame are refined (refine_cells) and checked
        # (cell_check) at once, and each frame takes its first that passes, in rank
        # order. A candidate keeps its refinement only if that improved it, left at
        # least min_indexed peaks and still matches; otherwise its Adam solution is
        # checked. One host sync per chunk, two to build the results.
        out: list[Optional[IndexResult]] = [None] * len(frames)
        fr = [d for d in frames if d["result"].A.shape[0] > 0]
        live = [i for i, d in enumerate(frames) if d["result"].A.shape[0] > 0]
        if not fr:
            return out
        F = len(fr)
        A0 = fr[0]["result"].A
        device, dtype = A0.device, A0.dtype
        min_indexed = self.refine.min_indexed
        for d in fr:
            n = d["positions"].shape[0]
            for key in ("intensities", "sigmas"):
                if d.get(key) is None:
                    d[key] = torch.zeros(n, dtype=d["positions"].dtype, device=d["positions"].device)
            if d.get("q") is None and (self.refine.cell or self.seed.rank_sigma is not None):
                d["q"] = self.lift(d["positions"], frame_index=d["frame_index"])

        softs = []
        for d in fr:
            rr = d["result"]
            soft = rr.soft_score
            if self.seed.rank_sigma is not None:
                predicted = torch.einsum("cij,cnj->cni", rr.A, rr.hkl.to(rr.A))
                soft = torch.exp(
                    -((predicted - d["q"]).square().sum(-1)) / (2 * self.seed.rank_sigma**2)
                ).sum(-1)
            softs.append(soft)
        n_cand = [int(d["result"].A.shape[0]) for d in fr]
        soft, valid, at = pad_index(softs, n_cand)
        rmsd = pad_index([d["result"].rmsd for d in fr], n_cand, at=at)[0]
        n_indexed = pad_index([d["result"].n_indexed for d in fr], n_cand, at=at)[0]
        A_pad = pad_index([d["result"].A for d in fr], n_cand, at=at)[0]
        ranked = rank_step(soft, rmsd, n_indexed, valid, RankParams(min_indexed))

        tc = self.target_cell
        check_params = CellCheckParams(
            (tc.a, tc.b, tc.c, tc.alpha, tc.beta, tc.gamma),
            self.cell_match.edge_tolerance,
            self.cell_match.angle_tolerance_rad,
        )
        cell_params = RefineCellsParams(
            self._cell_dofs,
            self.q_tolerance,
            self.refine.cell_iters,
            CELL_ROUNDS,
            self.cell_match.edge_tolerance,
            self.cell_match.angle_tolerance_rad,
        )
        R = max(1, int(self.refine.cell_batch))
        K = A_pad.shape[1]
        sizes = [int(d["positions"].shape[0]) for d in fr]
        wavelengths = [float(self._geometry_at(d["frame_index"])["wavelength"]) for d in fr]
        frame_ids = torch.arange(F, device=device)[:, None]
        resolved = torch.zeros(F, dtype=torch.bool, device=device)
        pick_chunk = torch.full((F,), -1, dtype=torch.long, device=device)
        pick_col = torch.zeros(F, dtype=torch.long, device=device)
        chunks = []
        if self.refine.cell:
            # every frame's candidates flattened once: a chunk's (frame, column)
            # candidates are then one gather of their runs of peaks
            csizes = [n for n in sizes for _ in range(R)]
            hkl_all = torch.cat([d["result"].hkl.reshape(-1, 3) for d in fr])
            sel_all = torch.cat([d["result"].indexed.reshape(-1) for d in fr])
            q_all = torch.cat([d["q"] for d in fr])
            cand_off, q_off, at_c, at_q = [], [], 0, 0
            for k_f, n_f in zip(n_cand, sizes):
                cand_off.append(at_c)
                q_off.append(at_q)
                at_c += k_f * n_f
                at_q += n_f
            sizes_t = torch.tensor(sizes, device=device)
            k_max = torch.tensor(n_cand, device=device) - 1
            crystal = torch.repeat_interleave(
                torch.arange(F * R, device=device), sizes_t.repeat_interleave(R), output_size=sum(csizes)
            )
            peak = torch.arange(len(crystal), device=device) - torch.repeat_interleave(
                (sizes_t.repeat_interleave(R).cumsum(0) - sizes_t.repeat_interleave(R)), sizes_t.repeat_interleave(R)
            )
            frame_of = crystal // R
            q_rows = torch.tensor(q_off, device=device)[frame_of] + peak
            cand_rows = torch.tensor(cand_off, device=device)[frame_of] + peak
            wl_c = torch.tensor([w for w in wavelengths for _ in range(R)], dtype=torch.float64).to(device, non_blocking=True)
        for start in range(0, K, R):
            index, real = take_step(ranked.order, ranked.n_eligible, TakeParams(start, R))
            A_c = A_pad[frame_ids, index].reshape(F * R, 3, 3)
            refined = None
            if self.refine.cell:
                k_sel = torch.minimum(index, k_max[:, None]).reshape(-1)[crystal]
                rows = cand_rows + k_sel * sizes_t[frame_of]
                refined = refine_cells_step(
                    A_c,
                    Ragged.from_sizes(q_all[q_rows], csizes),
                    Ragged.from_sizes(hkl_all[rows], csizes),
                    Ragged.from_sizes(sel_all[rows], csizes),
                    wl_c,
                    cell_params,
                )
                n_refined = torch.zeros(F * R, dtype=torch.long, device=device).index_add_(
                    0, crystal, refined.indexed.values.to(torch.long)
                )
                A_r = refined.A.to(dtype)
                checked = cell_check_step(torch.cat([A_r, A_c]), check_params)
                C = F * R
                keep = (
                    ~refined.dead & refined.improved & (n_refined >= min_indexed) & checked.match[:C]
                ).view(F, R)
                match = torch.where(keep, checked.match[:C].view(F, R), checked.match[C:].view(F, R))
            else:
                n_refined = None
                keep = torch.zeros(F, R, dtype=torch.bool, device=device)
                checked = cell_check_step(A_c, check_params)
                match = checked.match.view(F, R)
            col, hit = first_pass_step(real & match & ~resolved[:, None])
            pick_chunk = torch.where(hit, len(chunks), pick_chunk)
            pick_col = torch.where(hit, col, pick_col)
            chunks.append((index, refined, keep, checked, n_refined))
            resolved |= hit
            if bool((resolved | (ranked.n_eligible <= start + R)).all()):  # the chunk's sync
                break

        # every frame's pick from its chunk, as one (F, 12) table and one sync: the
        # kept refinement's values, else the Adam candidate's; the original
        # candidates' checks follow the refined ones (offset F R) when refined
        f_ids = torch.arange(F, device=device)
        table = torch.zeros((F, 12), dtype=torch.float64, device=device)
        for j, (index, refined, keep, checked, n_refined) in enumerate(chunks):
            k = f_ids * R + pick_col
            cand = index[f_ids, pick_col]
            off = F * R if refined is not None else 0
            kept = keep[f_ids, pick_col]
            n, rm, cell = n_indexed[f_ids, cand], rmsd[f_ids, cand], checked.cell[off + k]
            if refined is not None:
                n = torch.where(kept, n_refined[k], n)
                rm = torch.where(kept, refined.rmsd[k].to(rm.dtype), rm)
                cell = torch.where(kept[:, None], checked.cell[k], cell)
            part = torch.cat(
                [torch.stack([kept.to(torch.float64), n.to(torch.float64), rm.to(torch.float64)], 1),
                 cell.to(torch.float64),
                 cand.to(torch.float64)[:, None]], 1
            )
            table[:, 2:] = torch.where((pick_chunk == j)[:, None], part, table[:, 2:])
        table[:, 0] = pick_chunk.to(torch.float64)
        table[:, 1] = pick_col.to(torch.float64)
        values = table.tolist()  # sync
        adu = self._adu_per_photon()
        runs: dict = {}  # each chunk's refined runs, split once
        for f, (j, c, kept, n, rm, a, b, cc, al, be, ga, cand) in enumerate(values):
            if j < 0:
                continue
            j, c, cand = int(j), int(c), int(cand)
            index, refined, keep, checked, n_refined = chunks[j]
            k = f * R + c
            off = F * R if refined is not None else 0
            d = fr[f]
            rr = d["result"]
            if kept:
                if j not in runs:
                    runs[j] = (refined.hkl.runs(), refined.indexed.runs())
                A = refined.A[k].to(dtype)
                hkl = runs[j][0][k].to(torch.long)
                indexed = runs[j][1][k]
                B, U = checked.B[k], checked.U[k]
            else:
                A = rr.A[cand]
                hkl, indexed = rr.hkl[cand], rr.indexed[cand]
                B, U = checked.B[off + k], checked.U[off + k]
            out[live[f]] = IndexResult(
                frame_index=d["frame_index"],
                n_peaks=d["n_peaks"],
                n_indexed=int(n),
                rmsd=float(rm),
                A=A,
                U=U,
                B=B,
                cell=CellParams(a=a, b=b, c=cc, alpha=al, beta=be, gamma=ga),
                indexed_mask=indexed,
                hkl=hkl,
                positions=d["positions"],
                intensities=d["intensities"],
                sigmas=d["sigmas"],
                peak_background_sum=d.get("peak_bg"),
                peak_n_pixels=d.get("peak_npix"),
                peak_n_masked=d.get("peak_nmask"),
                adu_per_photon=adu,
            )
        return out

    def _positions_from_frame(self, r: PeakResult) -> tuple[Optional[Tensor], ...]:
        # Pull kept peak-blob centroids and photometry off a PeakResult, uncapped
        stats = r.kept_stats
        positions = torch.stack([stats.row_centroid, stats.col_centroid], dim=-1).to(
            device=self.device, dtype=self.dtype
        )
        intensities = stats.intensity_sum.to(device=self.device, dtype=self.dtype)
        sigmas = stats.intensity_sigma.to(device=self.device, dtype=self.dtype)
        weights = stats.posterior_mean.to(device=self.device, dtype=self.dtype)
        bg_sum = stats.background_sum.to(device=self.device, dtype=self.dtype)
        n_pix = stats.size.to(device=self.device, dtype=self.dtype)
        n_mask = stats.n_masked
        if n_mask is not None:
            n_mask = n_mask.to(device=self.device, dtype=self.dtype)
        return positions, intensities, sigmas, weights, bg_sum, n_pix, n_mask

    def _cap_peak_data(
        self,
        positions: Tensor,
        intensities: Optional[Tensor],
        sigmas: Optional[Tensor],
        weights: Optional[Tensor],
        peak_bg: Optional[Tensor] = None,
        peak_npix: Optional[Tensor] = None,
        peak_nmask: Optional[Tensor] = None,
    ) -> tuple[Optional[Tensor], ...]:
        # One frame's max_index_peaks brightest peaks in each array (the step cap_peaks)
        frame = (positions, intensities, sigmas, weights, peak_bg, peak_npix, peak_nmask)
        return cap_frames([frame], self.seed.max_index_peaks)[0]

    def _cap_frames(
        self,
        positions_by_frame: dict[int, Tensor],
        *fields_by_frame: Optional[dict[int, Tensor]],
    ) -> dict[int, tuple[Optional[Tensor], ...]]:
        # Every frame's max_index_peaks brightest peaks, aligned across the seven
        # per-peak arrays (positions, then the dicts in _cap_peak_data's order;
        # missing ones are None), in one call of the step cap_peaks
        keys = list(positions_by_frame)
        dicts = (*fields_by_frame, *(None,) * (6 - len(fields_by_frame)))
        frames = [
            (positions_by_frame[i], *((d or {}).get(i) for d in dicts)) for i in keys
        ]
        return dict(zip(keys, cap_frames(frames, self.seed.max_index_peaks)))

    def index_lattices(
        self,
        positions_by_frame: dict[int, Tensor],
        *,
        intensities_by_frame: dict[int, Tensor],
        sigmas_by_frame: dict[int, Tensor],
        weights_by_frame: dict[int, Tensor],
        peak_bg_by_frame: Optional[dict[int, Tensor]] = None,
        peak_npix_by_frame: Optional[dict[int, Tensor]] = None,
        peak_nmask_by_frame: Optional[dict[int, Tensor]] = None,
        maps_by_frame: Optional[dict[int, tuple]] = None,
        bright_threshold: float = 5.0,
        enrich_alpha: Optional[float] = None,
    ) -> dict[int, list[IndexResult]]:
        """Index up to ``SeedConfig.max_lattices`` lattices per frame.

        After each search the peaks an accepted lattice explains are removed,
        and the rest are searched again while at least six peaks remain on
        each side.

        Parameters
        ----------
        positions_by_frame : dict of int -> Tensor
            Per-frame (N, 2) peak ``(row, col)`` positions.
        intensities_by_frame, sigmas_by_frame, weights_by_frame : dict of int -> Tensor
            Peak intensities, sigmas, and detection posteriors aligned with
            ``positions_by_frame``.
        peak_bg_by_frame, peak_npix_by_frame, peak_nmask_by_frame : dict, optional
            Per-frame per-peak photometry as for :meth:`index_frames`, removed
            with the peaks so each lattice keeps its own.
        maps_by_frame : dict of int -> tuple, optional
            Per-frame ``(excess, var, mask, mean)`` maps. With ``enrich_alpha``,
            each lattice is integrated and gated as it is found; a rejected
            lattice is dropped, but its peaks are still removed.
        bright_threshold, enrich_alpha
            As for :meth:`index_frame_stream`.

        Returns
        -------
        dict of int -> list of IndexResult
            Accepted lattices keyed by frame index, in search order.
        """
        remaining = self._cap_frames(
            positions_by_frame,
            {i: intensities_by_frame[i] for i in positions_by_frame},
            {i: sigmas_by_frame[i] for i in positions_by_frame},
            {i: weights_by_frame[i] for i in positions_by_frame},
            peak_bg_by_frame,
            peak_npix_by_frame,
            peak_nmask_by_frame,
        )
        output = {}
        for n in range(1, self.seed.max_lattices + 1):
            if not remaining:
                break
            results = self.index_frames(
                {i: v[0] for i, v in remaining.items()},
                intensities_by_frame={i: v[1] for i, v in remaining.items()},
                sigmas_by_frame={i: v[2] for i, v in remaining.items()},
                weights_by_frame={i: v[3] for i, v in remaining.items()},
                peak_bg_by_frame={i: v[4] for i, v in remaining.items()},
                peak_npix_by_frame={i: v[5] for i, v in remaining.items()},
                peak_nmask_by_frame={i: v[6] for i, v in remaining.items()},
            )
            next_remaining = {}
            fresh = {
                i: result
                for i, result in results.items()
                if not any(_same_lattice(r.A, result.A) for r in output.get(i, []))
            }
            if enrich_alpha is not None:
                self._integrate_results(
                    [
                        (result, *maps_by_frame[i])
                        for i, result in fresh.items()
                        if (maps_by_frame or {}).get(i) is not None
                    ],
                    bright_threshold,
                    enrich_alpha=enrich_alpha,
                )
            for i, result in results.items():
                previous = output.setdefault(i, [])
                if i not in fresh:
                    continue
                maps = (maps_by_frame or {}).get(i)
                gated = enrich_alpha is not None and maps is not None
                if not gated or (
                    result.enrich_p is not None and result.enrich_p <= enrich_alpha
                ):
                    previous.append(result)
                if n == self.seed.max_lattices:
                    continue
                # Removes the peaks this lattice explains and searches the rest
                q = self.lift(result.positions, frame_index=i)
                hkl = torch.round(q @ torch.linalg.inv_ex(result.A)[0].T)
                assigned = (hkl @ result.A.T - q).norm(dim=-1) < (
                    self.seed.peel_radius or self.q_tolerance
                )
                if (
                    int(assigned.sum()) >= MIN_PEAKS_PER_LATTICE
                    and int((~assigned).sum()) >= MIN_PEAKS_PER_LATTICE
                ):
                    next_remaining[i] = tuple(
                        None if v is None else v[~assigned] for v in remaining[i]
                    )
            remaining = next_remaining
        return output

    def index_stream(
        self,
        peak_stream: Iterable[PeakResult],
        batch_size: int = 8,
        bright_threshold: float = 5.0,
        enrich_alpha: Optional[float] = None,
    ) -> IndexStream["IndexResult"]:
        """Index a peak stream lazily, one element per accepted lattice.

        Parameters
        ----------
        peak_stream, batch_size, bright_threshold, enrich_alpha
            As for :meth:`index_frame_stream`.

        Returns
        -------
        IndexStream
            Accepted lattices, sharing the statistics of the underlying
            :class:`FrameIndexStream`.
        """
        return self.index_frame_stream(
            peak_stream, batch_size, bright_threshold, enrich_alpha
        ).flatten()

    def index_frame_stream(
        self,
        peak_stream: Iterable[PeakResult],
        batch_size: int = 8,
        bright_threshold: float = 5.0,
        enrich_alpha: Optional[float] = None,
    ) -> "FrameIndexStream":
        """Index a peak stream lazily, one element per input frame.

        Parameters
        ----------
        peak_stream : iterable of PeakResult
            Per-frame peak results, with their pixel maps.
        batch_size : int, default 8
            Frames per refinement batch; their pixel maps are held until the
            batch is yielded.
        bright_threshold : float, default 5.0
            Whitened threshold that marks a pixel bright for the enrichment test.
        enrich_alpha : float, optional
            Largest ``enrich_p`` kept, applied to each lattice before overlap
            exclusion; ``None`` disables the gate.

        Returns
        -------
        FrameIndexStream
            One result per input frame, unindexed frames included. With
            ``IntegrateConfig.enabled`` and pixel maps on the peak results, each
            accepted lattice carries its integrated predicted reflections.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        stats = IndexStats()

        fields = ("pos", "I", "sig", "w", "peak_bg", "peak_npix", "peak_nmask")

        def _flush(buf: list[dict]) -> Iterator[FrameIndexResult]:
            # the batch's max_index_peaks brightest peaks per frame, in one step call
            capped = cap_frames(
                [tuple(b[f] for f in fields) for b in buf], self.seed.max_index_peaks
            )
            for b, values in zip(buf, capped):
                b.update(zip(fields, values))
            hits = [b for b in buf if len(b["pos"]) >= MIN_PEAKS_TO_INDEX]
            results = self.index_lattices(
                {b["idx"]: b["pos"] for b in hits},
                intensities_by_frame={b["idx"]: b["I"] for b in hits},
                sigmas_by_frame={b["idx"]: b["sig"] for b in hits},
                weights_by_frame={b["idx"]: b["w"] for b in hits},
                peak_bg_by_frame={b["idx"]: b["peak_bg"] for b in hits},
                peak_npix_by_frame={b["idx"]: b["peak_npix"] for b in hits},
                peak_nmask_by_frame={b["idx"]: b["peak_nmask"] for b in hits},
                maps_by_frame={
                    b["idx"]: (b["excess"], b["var"], b["mask"], b["mean"])
                    for b in hits
                    if self.integrate.enabled and b["excess"] is not None
                },
                bright_threshold=bright_threshold,
                enrich_alpha=enrich_alpha,
            )
            # every crystal of the batch not yet integrated, in one call
            self._integrate_results(
                [
                    (r, b["excess"], b["var"], b["mask"], b["mean"])
                    for b in buf
                    if self.integrate.enabled and b["excess"] is not None
                    for r in results.get(b["idx"], [])
                    if r.enrich_p is None
                ],
                bright_threshold,
                enrich_alpha=enrich_alpha,
            )
            kept = []
            for b in buf:
                crystals = results.get(b["idx"], [])
                if enrich_alpha is not None:
                    crystals = [
                        r
                        for r in crystals
                        if r.enrich_p is not None and r.enrich_p <= enrich_alpha
                    ]
                kept.append(crystals)
            self._flag_overlaps([], frames=kept)  # every frame of the batch at once
            for b, crystals in zip(buf, kept):
                stats.indexed += bool(crystals)
                stats.crystals += len(crystals)
                yield FrameIndexResult(
                    b["idx"],
                    crystals,
                    b["pos"],
                    b["I"],
                    peak_background_sum=b["peak_bg"],
                    peak_n_pixels=b["peak_npix"],
                    peak_n_masked=b["peak_nmask"],
                    adu_per_photon=self._adu_per_photon(),
                )

        def _gen() -> Iterator[FrameIndexResult]:
            buf: list[dict] = []
            for r in peak_stream:
                stats.frames += 1
                stats.hits += len(r) >= MIN_PEAKS_TO_INDEX
                (
                    positions,
                    intensities,
                    sigmas,
                    weights,
                    peak_bg,
                    peak_npix,
                    peak_nmask,
                ) = self._positions_from_frame(r)
                buf.append(
                    dict(
                        idx=r.frame_index or 0,
                        pos=positions,
                        I=intensities,
                        sig=sigmas,
                        w=weights,
                        peak_bg=peak_bg,
                        peak_npix=peak_npix,
                        peak_nmask=peak_nmask,
                        excess=r.scores.get("excess") if r.scores else None,
                        var=r.var,
                        mask=r.valid_mask,
                        mean=r.mean,
                    )
                )
                if len(buf) >= batch_size:
                    yield from _flush(buf)
                    buf = []
            if buf:
                yield from _flush(buf)

        return FrameIndexStream(_gen(), stats=stats)

    def _flag_overlaps(self, crystals: list[IndexResult], frames: Optional[list[list[IndexResult]]] = None) -> None:
        # disk pixels shared with any predicted disk on the panel, across all lattices
        # of a frame; with frames, every frame of a batch at once (frames never share)
        if frames is not None:
            runs = [[r for r in fr if r._integration_positions is not None] for fr in frames]
            active = [r for run in runs for r in run]
            group_sizes = [sum(len(r._integration_positions) for r in run) for run in runs]
        else:
            active = [r for r in crystals if r._integration_positions is not None]
            group_sizes = None
        if not active:
            return
        positions = torch.cat([r._integration_positions for r in active])
        # panel 0 is off-panel; placements are (min_ss, max_ss, min_fs, max_fs)
        panel = torch.zeros(len(positions), dtype=torch.long, device=positions.device)
        panels = self.geometry.get("panels") or {}
        if panels:
            ss_fs = torch.tensor(
                [
                    [d["min_ss"], d["max_ss"], d["min_fs"], d["max_fs"]]
                    for d in panels.values()
                ],
                dtype=positions.dtype,
                device=positions.device,
            )
            rows, cols = positions[:, :1], positions[:, 1:]
            inside = (
                (rows >= ss_fs[:, 0])
                & (rows <= ss_fs[:, 1])
                & (cols >= ss_fs[:, 2])
                & (cols <= ss_fs[:, 3])
            )
            ids = torch.arange(1, len(panels) + 1, device=positions.device)
            panel = torch.where(inside, ids, 0).amax(1)
        radius = torch.cat(
            [
                (
                    r._integration_radius
                    if r._integration_radius is not None
                    else positions.new_full(
                        (len(r._integration_positions),), self._radii()[0]
                    )
                )
                for r in active
            ]
        )
        shared = disk_overlap_counts(positions, radius, panel, group_sizes)
        offset = 0
        for r in active:
            count = len(r._integration_positions)
            r.predicted_n_overlap = shared[offset : offset + count][
                r._integration_valid
            ]
            offset += count
            r._integration_positions = r._integration_valid = None
            r._integration_radius = None

    def _reflection_radii(self, q: Tensor) -> tuple:
        # The learned shell radius for every reflection; the base disk until learned
        base = self._radii()
        if self._radius_by_q is None or not self.integrate.shell_disk:
            return base
        edges, shell = self._radius_by_q
        k = torch.bucketize(q, edges.to(q)).clamp(1, len(shell)) - 1
        return annulus_for_disk(
            torch.tensor(shell, dtype=q.dtype, device=q.device)[k], base
        )

    def _stack_profiles(self, excess, var, valid, positions, pred) -> None:
        # Stacks excess, clipped at 10 sigma, around the predictions per |q| shell
        if not len(positions):
            return
        if not self._profile_acc:  # equal-volume |q| shells to the detector edge
            edges = torch.linspace(0.0, 1.0, 13, dtype=torch.float32) ** (1 / 3)
            edges = (edges * self._q_max).to(self.device)
            edges[-1] = float("inf")
            zeros = torch.zeros(12, 9, dtype=torch.float32, device=self.device)
            self._profile_acc = [edges, zeros, zeros.clone(), zeros.clone()]
        acc = self._profile_acc
        clipped = torch.minimum(excess, 10.0 * var.clamp_min(1e-12).sqrt())
        total, counts, sq = ring_sums(
            clipped, positions, pixel_valid=valid, max_radius=8, squares=True
        )
        shell = torch.bucketize(pred.resolution.to(acc[0]), acc[0])
        k = shell.clamp(1, len(acc[0]) - 1) - 1
        for buf, v in zip(acc[1:], (total, counts, sq)):
            buf.index_add_(0, k.to(buf.device), v.to(buf))

    def start_profile_stacking(self) -> None:
        """Stack profiles around the predictions from now on."""
        self._profile_acc = []

    def finish_profile_stacking(self) -> Optional[list[float]]:
        """Set and return the per-shell disk radii (px)."""
        acc, self._profile_acc = self._profile_acc, None
        if not acc or float(acc[2][:, 0].sum()) <= 0:
            return None
        radii = radius_by_shell(
            acc[1].cpu(), acc[2].cpu(), acc[3].cpu(), self._radii()[0]
        )
        self._radius_by_q = (acc[0].float(), radii)
        return radii

    def _aperture(self) -> str:
        return self._resolved_aperture or self.integrate.aperture

    def _radii(self) -> tuple[float, float, float]:
        if self.integrate.radii is not None:
            r_disk, r_in, r_out = (float(r) for r in self.integrate.radii)
            return r_disk, r_in, r_out
        return self._measured_radii or FALLBACK_RADII

    def _adu_per_photon(self) -> float:
        if self.integrate.adu_per_photon is not None:
            return float(self.integrate.adu_per_photon)
        if self._measured_gain is not None and self._measured_gain > 0:
            return float(self._measured_gain)
        if self._geometry_gain is not None and self._geometry_gain > 0:
            return float(self._geometry_gain)
        return 1.0

    def _signal_gain(self) -> float:
        """Variance per unit of signal of a sum over a whole spot (ADU per photon).

        A gain measured on single pixels falls short of it by the charge a photon
        leaves in the neighbours: it is scaled by ``1 + 2 sum rho`` over the
        neighbour correlations. A gain given (``IntegrateConfig.adu_per_photon``,
        the geometry's) is per photon already.
        """
        if self.integrate.adu_per_photon is None and self._measured_gain is not None and self._measured_gain > 0:
            return float(self._measured_gain) * (1.0 + 2.0 * sum(r for _, r in self._pixel_rho))
        return self._adu_per_photon()

    def _integration_maps(self, device) -> dict:
        # the step integrate's keyword maps for model_var, on ``device``
        def on(t):
            return None if t is None else t.to(device)

        return dict(read=on(self._read_map), local_coef=on(self._local_coef), local_mask=on(self._local_mask))

    #: candidates drawn per spot-free box kept, and the seed of the draw
    NULL_CANDIDATES, NULL_SEED = 4, 1729

    def _null_boxes(self, results, fslot, fid, positions, radii, raw, var_maps, mean_maps, valid, iparams, imaps):
        """Integrate ``integrate.null_boxes`` spot-free positions per frame of the
        call: farther than a stamp and a disk from every prediction and found peak
        of the frame, each with the radii of its nearest prediction. Every result
        on the frame gets them as ``null_boxes``."""
        from ..steps._ragged import Ragged

        F, H, W = raw.shape
        dev, dt = raw.device, positions.dtype
        K = int(self.integrate.null_boxes)
        R = int(iparams.extent) + math.ceil(float(radii[:, 0].max())) + 1
        if H <= 2 * R or W <= 2 * R:
            return
        g = torch.Generator(device=dev)
        g.manual_seed(self.NULL_SEED + min(int(r.frame_index or 0) for r in results))
        M = K * self.NULL_CANDIDATES
        rr = torch.randint(R, H - R, (F, M), device=dev, generator=g)
        cc = torch.randint(R, W - R, (F, M), device=dev, generator=g)
        cand = torch.stack([rr, cc], -1).to(dt)
        peak_frame = [int(fslot[k]) for k in range(len(results))]
        centres, frames, rad = [], [], []
        for f in range(F):
            on = fid == f
            pred = positions[on]
            if pred.shape[0] == 0:
                continue
            found = [results[k].positions.to(dt) for k in range(len(results)) if peak_frame[k] == f]
            avoid = torch.cat([pred, *found]) if found else pred
            far = torch.cdist(cand[f], avoid).amin(1) > R
            ok = far & valid[f, rr[f], cc[f]]
            take = torch.where(ok)[0][:K]  # sync
            if take.numel() == 0:
                continue
            near = torch.cdist(cand[f, take], pred).argmin(1)
            centres.append(cand[f, take])
            frames.append(f)
            rad.append(radii[on][near])
        if not centres:
            return
        sizes = [0] * F
        for f, c in zip(frames, centres):
            sizes[f] = int(c.shape[0])
        offs = torch.tensor([0, *torch.tensor(sizes).cumsum(0).tolist()], device=dev)
        nb = integrate_step(
            Ragged(torch.cat(centres), offs, sizes), torch.arange(F, device=dev), torch.cat(rad), raw, var_maps,
            mean_maps, valid, iparams, **imaps,
        )
        excess = nb.intensity + nb.n_pixels.to(nb.intensity.dtype) * nb.background - nb.bg_model
        out = dict(positions=torch.cat(centres), excess=excess, model_var=nb.model_var,
                   model_var_photon=nb.model_var_photon, background_model=nb.bg_model, n_pixels=nb.n_pixels,
                   n_masked=nb.n_masked)
        starts = [0, *torch.tensor(sizes).cumsum(0).tolist()]
        for k, r in enumerate(results):
            f = peak_frame[k]
            if sizes[f]:
                a, b = starts[f], starts[f + 1]
                r.null_boxes = {name: v[a:b] for name, v in out.items()}

    #: crystals x box hkl per predict call; more crystals go in several calls
    PREDICT_BUDGET = 2**26

    @torch.no_grad()
    def _integrate_results(
        self,
        items: list[tuple],
        bright_threshold: float = 5.0,
        enrich_alpha: Optional[float] = None,
    ) -> None:
        """:meth:`_integrate_result` for every ``(result, excess, var, valid_mask,
        mean)`` of ``items`` at once: the same per-crystal outputs, with the
        work batched over the crystals (the steps ``predict`` and ``integrate``)
        and a few host syncs per call instead of many per crystal."""
        items = list(items)
        if not items:
            return
        if any(it[4] is None for it in items):  # integrate_rings needs the mean
            for it in items:
                self._integrate_result(*it, bright_threshold, enrich_alpha=enrich_alpha)
            return
        from ..steps._ragged import Ragged
        from .integrate import ENRICH_RADIUS

        results = [it[0] for it in items]
        slot: dict[int, int] = {}
        maps = []
        for it in items:
            if id(it[1]) not in slot:
                slot[id(it[1])] = len(maps)
                maps.append(it[1:])
        ex0 = maps[0][0]
        dt, dev = ex0.dtype, ex0.device
        H, W = int(ex0.shape[-2]), int(ex0.shape[-1])
        if self._q_max is None:
            self._q_max = detector_q_max(self.geometry, (H, W))
        C = len(results)
        F = len(maps)
        fslot = torch.tensor([slot[id(it[1])] for it in items], device=dev)
        geoms = [self._geometry_at(r.frame_index) for r in results]
        wl_host = [float(g["wavelength"]) for g in geoms]
        wl = torch.tensor(wl_host, dtype=dt, device=dev)
        bw = self.integrate.bandwidth
        eta0 = math.radians(self.integrate.mosaicity_deg)
        r_size = self.integrate.domain_size_recip
        A_all = torch.stack([r.A for r in results]).to(dt)

        # 1. mosaicity from each crystal's indexed peaks (estimate_mosaicity)
        eta = torch.full((C,), eta0, dtype=torch.float64, device=dev)
        if self.integrate.mosaicity_from_data:
            sizes_p = [int(r.hkl.shape[0]) for r in results]
            cid_p = torch.repeat_interleave(torch.arange(C, device=dev), torch.tensor(sizes_p, device=dev))
            hkl_p = torch.cat([r.hkl for r in results]).to(dt)
            used = torch.cat([r.indexed_mask for r in results]).to(dev)
            q_p = torch.einsum("nj,nij->ni", hkl_p, A_all[cid_p])
            qn = torch.linalg.vector_norm(q_p, dim=-1)
            wl_p = wl[cid_p]
            S = q_p * wl_p[:, None]
            Sz = S[:, 2] + 1.0
            eps = torch.sqrt(S[:, 0] ** 2 + S[:, 1] ** 2 + Sz * Sz) - 1.0
            r_s = ((eps.abs() / wl_p) - 0.5 * wl_p * bw * qn * qn).clamp_min(0.0)
            w = used.to(dt)
            count = torch.zeros(C, dtype=torch.long, device=dev).index_add_(0, cid_p, used.long())
            denom = torch.zeros(C, dtype=dt, device=dev).index_add_(0, cid_p, qn * qn * w).double()
            num = torch.zeros(C, dtype=dt, device=dev).index_add_(0, cid_p, qn * r_s * w).double()
            fit = 2.0 * (num / denom) * math.sqrt(math.pi / 2.0)
            fit = torch.where(torch.isfinite(fit), fit, eta0).clamp(
                math.radians(self.integrate.mosaicity_min_deg), math.radians(self.integrate.mosaicity_max_deg)
            )
            eta = torch.where((count >= MOSAICITY_MIN_PEAKS) & (denom > 1e-12), fit, eta)

        # 2. the reflections on each crystal's Ewald shell (the step predict), one
        # hkl box for all: the largest of the crystals' own boxes
        q_max_host = [self._q_max * float(self.geometry["wavelength"]) / w_ for w_ in wl_host]
        norms = torch.linalg.vector_norm(torch.linalg.inv(A_all.detach().cpu()), dim=2)  # sync
        maxima = torch.ceil(torch.tensor(q_max_host, dtype=norms.dtype)[:, None] * norms).to(torch.long)
        box = _hkl_box(tuple(maxima.amax(0).tolist()), self.target_cell.centering, dt, dev)
        q_max_t = torch.tensor(q_max_host, dtype=dt, device=dev)
        params = PredictParams(r_size, bw, self.integrate.predict_sigma, self.integrate.partiality_threshold)
        per = max(1, self.PREDICT_BUDGET // max(int(box.shape[0]), 1))
        cs, ms, qs, ns = [], [], [], []
        for c0 in range(0, C, per):
            c1 = min(C, c0 + per)
            out = predict_step(A_all[c0:c1], box, q_max_t[c0:c1], eta[c0:c1].to(dt), wl[c0:c1], params)
            c_k, m_k = out.keep.nonzero(as_tuple=True)  # sync
            cs.append(c_k + c0)
            ms.append(m_k)
            qs.append(out.q[c_k, m_k])
            ns.append(out.resolution[c_k, m_k])
        crystal, m_idx, q, qn = (torch.cat(v) for v in (cs, ms, qs, ns))
        positions = torch.empty((q.shape[0], 2), dtype=dt, device=dev)
        by_geometry: dict[int, list[int]] = {}
        for k, g in enumerate(geoms):
            by_geometry.setdefault(id(g), []).append(k)
        if len(by_geometry) == 1:
            positions = q_to_detector(q, geoms[0], dtype=dt)
        else:
            for ks in by_geometry.values():
                rows = torch.isin(crystal, torch.tensor(ks, device=dev))
                positions[rows] = q_to_detector(q[rows], geoms[ks[0]], dtype=dt)
        on = (positions[:, 0] >= 0) & (positions[:, 0] <= H - 1) & (positions[:, 1] >= 0) & (positions[:, 1] <= W - 1)
        on = torch.where(on)[0]  # sync
        crystal, m_idx, q, qn, positions = crystal[on], m_idx[on], q[on], qn[on], positions[on]
        hkl = box[m_idx].to(torch.long)
        sizes = torch.bincount(crystal, minlength=C).tolist()  # sync
        offsets = [0]
        for n in sizes:
            offsets.append(offsets[-1] + n)
        N = offsets[-1]

        # 3. the enrichment test (spot_enrichment): bright maps once per frame
        valid = torch.stack(
            [m[2] if m[2] is not None else torch.ones((H, W), dtype=torch.bool, device=dev) for m in maps]
        )
        z = torch.stack([m[0] / m[1].clamp_min(1e-12).sqrt() for m in maps])
        z = torch.where(valid, z, z.new_full((), float("-inf")))
        zmax = torch.nn.functional.max_pool2d(
            z[:, None], kernel_size=2 * ENRICH_RADIUS + 1, stride=1, padding=ENRICH_RADIUS
        )[:, 0]
        bright = zmax > bright_threshold
        del z, zmax
        bright_valid = (bright & valid).sum((1, 2)).double()
        valid_total = valid.sum((1, 2)).double()
        fid = fslot[crystal]
        centre = torch.round(positions).to(torch.long)
        rr = centre[:, 0].clamp(0, H - 1)
        cc = centre[:, 1].clamp(0, W - 1)
        keep = valid[fid, rr, cc]
        keep_total = torch.zeros(C, dtype=torch.float64, device=dev).index_add_(0, crystal, keep.double())
        n_bright = torch.zeros(C, dtype=torch.float64, device=dev).index_add_(
            0, crystal, (bright[fid, rr, cc] & keep).double()
        )
        del bright
        p_rate = bright_valid[fslot] / valid_total[fslot].clamp_min(1.0)
        n_keep = keep_total.clamp_min(1.0)
        enrichment = torch.where(
            p_rate > 0, (n_bright / n_keep) / p_rate, torch.where(n_bright > 0, torch.inf, 0.0)
        )
        lam = n_keep * p_rate
        tail = torch.special.gammainc(n_bright.float(), lam.float()).double()
        enrich_p = torch.where(n_bright == 0, 1.0, torch.where(lam <= 0, 0.0, tail))

        # 4. disk-minus-annulus integration (the step integrate)
        radii = self._reflection_radii(qn)
        radii = torch.stack([torch.as_tensor(r, dtype=dt, device=dev).expand(N) for r in radii], dim=1)
        extent = math.ceil(float(radii[:, 2].max())) if N else 0  # sync
        raw = torch.stack([m[0] + m[3].to(dt) for m in maps])
        var_maps = torch.stack([m[1] for m in maps])
        mean_maps = torch.stack([m[3].to(dt) for m in maps])
        iparams = IntegrateParams(
            self._signal_gain(), float(self._bg_annulus_pixels or 0.0), extent, float(self._var_scale2),
            tuple(self._pixel_rho), math.ceil(float(radii[:, 0].max())) if N else 0, tuple(self._local_radii),
        )
        imaps = self._integration_maps(dev)
        ig = integrate_step(
            Ragged(positions, torch.tensor(offsets, device=dev), sizes),
            fslot,
            radii,
            raw,
            var_maps,
            mean_maps,
            valid,
            iparams,
            **imaps,
        )
        if self.integrate.null_boxes > 0 and N:
            self._null_boxes(results, fslot, fid, positions, radii, raw, var_maps, mean_maps, valid, iparams, imaps)
        del raw, mean_maps
        stored = torch.isfinite(ig.sigma)

        # 5. found peaks: their resolution (the diffraction limit) and whether a
        # found peak explains each prediction
        psizes = [int(r.positions.shape[0]) for r in results]
        peaks = torch.cat([r.positions for r in results]).to(dt) if sum(psizes) else positions.new_empty((0, 2))
        peak_res = positions.new_empty(0)
        if peaks.shape[0]:
            if len(by_geometry) == 1:
                peak_res = detector_to_q(peaks, geoms[0]).norm(dim=-1) * A_INV_TO_NM_INV
            else:
                pcid = torch.repeat_interleave(torch.arange(C, device=dev), torch.tensor(psizes, device=dev))
                peak_res = torch.empty(peaks.shape[0], dtype=dt, device=dev)
                for ks in by_geometry.values():
                    rows = torch.isin(pcid, torch.tensor(ks, device=dev))
                    peak_res[rows] = detector_to_q(peaks[rows], geoms[ks[0]]).norm(dim=-1) * A_INV_TO_NM_INV
        explained = torch.zeros(N, dtype=torch.bool, device=dev)
        if N and peaks.shape[0]:
            R, P = max(sizes), max(psizes)
            pred_pad = positions.new_zeros((C, R, 2))
            peak_pad = positions.new_full((C, P, 2), 1e9)
            row = torch.arange(N, device=dev) - torch.tensor(offsets[:-1], device=dev)[crystal]
            pred_pad[crystal, row] = positions
            poff = [0]
            for n in psizes:
                poff.append(poff[-1] + n)
            pcrys = torch.repeat_interleave(torch.arange(C, device=dev), torch.tensor(psizes, device=dev))
            prow = torch.arange(peaks.shape[0], device=dev) - torch.tensor(poff[:-1], device=dev)[pcrys]
            peak_pad[pcrys, prow] = peaks
            near = torch.empty((C, R), dtype=dt, device=dev)
            step = max(1, (2**27) // max(R * P, 1))
            for c0 in range(0, C, step):
                near[c0 : c0 + step] = torch.cdist(pred_pad[c0 : c0 + step], peak_pad[c0 : c0 + step]).amin(2)
            explained = near[crystal, row] < EXPLAINED_RADIUS_PX

        # 6. the per-crystal decisions on the host, from one transfer
        per_refl = torch.stack(
            [ig.sigma.double(), ig.intensity.double(), qn.double(), explained.double()]
        ).cpu().numpy()
        per_crys = torch.stack([eta, n_bright, enrichment, enrich_p]).cpu().numpy()
        peak_host = peak_res.double().cpu()
        isizes = [int(r.indexed_mask.shape[0]) for r in results]
        indexed_host = torch.cat([r.indexed_mask.to(dev) for r in results]).cpu().split(isizes)  # one copy
        kept_idx = torch.where(stored)[0]  # sync: the stored reflections, compacted
        kept = dict(
            hkl=hkl[kept_idx], positions=positions[kept_idx], intensities=ig.intensity[kept_idx],
            sigmas=ig.sigma[kept_idx], peak=ig.peak[kept_idx], background=ig.background[kept_idx],
            n_pixels=ig.n_pixels[kept_idx], bg_model=ig.bg_model[kept_idx], bg_model_var=ig.bg_model_var[kept_idx],
            n_pixels_total=ig.n_total[kept_idx], n_masked=ig.n_masked[kept_idx],
            model_var=ig.model_var[kept_idx], model_var_photon=ig.model_var_photon[kept_idx],
        )
        import numpy as np

        sig_h, int_h, res_h, expl_h = per_refl
        stored_h = np.isfinite(sig_h)
        kept_off = np.concatenate([[0], np.cumsum([stored_h[offsets[k]:offsets[k + 1]].sum() for k in range(C)])]).astype(int)
        poff = [0]
        for n in psizes:
            poff.append(poff[-1] + n)
        for k, result in enumerate(results):
            s, e = offsets[k], offsets[k + 1]
            result.mosaicity = float(per_crys[0, k])
            result.n_bright = int(per_crys[1, k])
            result.enrichment = float(per_crys[2, k])
            result.enrich_p = float(per_crys[3, k])
            if enrich_alpha is not None and result.enrich_p > enrich_alpha:
                continue
            if e == s:
                result.predicted_hkl = hkl[s:e]
                result.predicted_positions = positions[s:e]
                for name in ("intensities", "sigmas", "peak", "background", "n_pixels", "bg_model",
                             "bg_model_var", "n_pixels_total", "n_masked", "model_var", "model_var_photon"):
                    setattr(result, "predicted_" + name, ex0.new_empty(0))
                continue
            sig, inten, res = sig_h[s:e], int_h[s:e], res_h[s:e]
            sig_ok = np.isfinite(sig) & (sig > 0)
            falloff = None
            if sig_ok.any():
                falloff = falloff_resolution_limit(
                    torch.from_numpy(res[sig_ok]).to(dt) * A_INV_TO_NM_INV,
                    torch.from_numpy(inten[sig_ok]).to(dt) / torch.from_numpy(sig[sig_ok]).to(dt),
                    target=self.integrate.resolution_isigma,
                    nbins=self.integrate.resolution_nbins,
                    min_refl=self.integrate.resolution_min_refl,
                )
            result.falloff_limit = falloff
            pr = peak_host[poff[k]:poff[k + 1]] if psizes[k] else None
            idx_k = torch.where(indexed_host[k])[0]
            drl = None
            if pr is not None and indexed_host[k].shape == pr.shape and len(idx_k):
                top = torch.sort(pr[idx_k]).values
                drl = float(top[-min(2, len(top))])
            if drl is not None and falloff is not None:
                drl = max(drl, falloff)
            elif drl is None:
                drl = falloff
            if drl is None:
                drl = float("inf")
            result.diffraction_limit = drl
            inner = sig_ok & (expl_h[s:e] == 0) & (res * A_INV_TO_NM_INV <= drl)
            n_in = int(inner.sum())
            p_un = 0.0
            if n_in:
                zz = float((inten[inner] / sig[inner]).sum()) / math.sqrt(n_in)
                p_un = 0.5 * math.erfc(zz / math.sqrt(2.0))
            result.enrich_p = max(result.enrich_p, p_un)
            if enrich_alpha is not None and result.enrich_p > enrich_alpha:
                continue
            if self._profile_acc is not None:
                f = int(slot[id(items[k][1])])
                ex_f, var_f, val_f = maps[f][0], maps[f][1], maps[f][2]
                pred_k = PredictedReflections(hkl[s:e], positions[s:e], q[s:e], qn[s:e])
                self._stack_profiles(ex_f, var_f, val_f, positions[s:e], pred_k)
            if math.isfinite(drl) and drl > 0.0:
                q_rep = drl / A_INV_TO_NM_INV
            elif pr is not None:
                q_rep = float(pr.to(dt).median()) / A_INV_TO_NM_INV
            else:
                q_rep = 0.0
            eta_k, wl_k = result.mosaicity, wl_host[k]
            result.profile_radius = r_size + 0.5 * eta_k * q_rep + 0.5 * wl_k * bw * q_rep * q_rep
            a, b = int(kept_off[k]), int(kept_off[k + 1])
            for name, values in kept.items():
                setattr(result, "predicted_" + name, values[a:b])
            result._integration_positions = positions[s:e]
            result._integration_radius = radii[s:e, 0]
            result._integration_valid = stored[s:e]

    def _integrate_result(
        self,
        result: IndexResult,
        excess: Tensor,
        var: Tensor,
        valid_mask: Optional[Tensor],
        mean: Optional[Tensor] = None,
        bright_threshold: float = 5.0,
        enrich_alpha: Optional[float] = None,
    ) -> None:
        # Predicts and integrates the full lattice of result.A into predicted_*
        frame_shape = (int(excess.shape[-2]), int(excess.shape[-1]))
        if self._q_max is None:
            self._q_max = detector_q_max(self.geometry, frame_shape)

        geometry = self._geometry_at(result.frame_index)
        wavelength = float(geometry["wavelength"])
        eta = math.radians(self.integrate.mosaicity_deg)
        r_size = self.integrate.domain_size_recip
        indexed = torch.where(result.indexed_mask)[0]
        if self.integrate.mosaicity_from_data and len(indexed):
            q_pred = result.hkl[indexed].to(excess.dtype) @ result.A.to(
                excess.dtype
            ).transpose(-1, -2)
            eta, r_size = estimate_mosaicity(
                q_pred,
                wavelength=wavelength,
                bandwidth=self.integrate.bandwidth,
                prior_eta=math.radians(self.integrate.mosaicity_deg),
                eta_min=math.radians(self.integrate.mosaicity_min_deg),
                eta_max=math.radians(self.integrate.mosaicity_max_deg),
                r_size_floor=self.integrate.domain_size_recip,
            )
        result.mosaicity = eta
        # The detector's |q| range scales as 1 / lambda at this frame's wavelength
        pred = predict_reflections(
            result.A.to(excess.dtype),
            geometry,
            q_max=self._q_max * float(self.geometry["wavelength"]) / wavelength,
            eta=eta,
            r_size=r_size,
            bandwidth=self.integrate.bandwidth,
            predict_sigma=self.integrate.predict_sigma,
            partiality_threshold=self.integrate.partiality_threshold,
            centering=self.target_cell.centering,
            frame_shape=frame_shape,
        )
        # every reflection is integrated where the lattice predicts it
        positions = pred.positions.to(excess.dtype)
        result.n_bright, result.enrichment, result.enrich_p = spot_enrichment(
            positions, excess, var, bright_threshold, pixel_valid=valid_mask
        )
        if enrich_alpha is not None and result.enrich_p > enrich_alpha:
            return
        if len(pred) == 0:
            result.predicted_hkl = pred.hkl
            result.predicted_positions = pred.positions
            for name in (
                "intensities",
                "sigmas",
                "peak",
                "background",
                "n_pixels",
                "bg_model",
                "bg_model_var",
                "n_pixels_total",
                "n_masked",
                "n_overlap",
                "model_var",
                "model_var_photon",
            ):
                setattr(result, "predicted_" + name, excess.new_empty(0))
            return
        radii = self._reflection_radii(pred.resolution.to(excess.dtype))
        (
            positions,
            intensity,
            sigma,
            peak,
            background,
            n_pix,
            bg_model,
            bg_var,
            n_total,
            n_masked,
            model_var,
            model_var_photon,
        ) = integrate_rings(
            positions,
            excess,
            var,
            mean=mean.to(excess.dtype) if mean is not None else None,
            pixel_valid=valid_mask,
            adu_per_photon=self._signal_gain(),
            n_bg=self._bg_annulus_pixels,
            radii=radii,
            var_scale2=self._var_scale2,
            rho=self._pixel_rho,
            local_radii=self._local_radii,
            **self._integration_maps(excess.device),
        )
        peak_res_nm = None
        if result.positions.numel() > 0:
            peak_q = detector_to_q(result.positions.to(excess.dtype), geometry)
            peak_res_nm = peak_q.norm(dim=-1) * A_INV_TO_NM_INV

        sig_ok = torch.isfinite(sigma) & (sigma > 0)
        measured = torch.where(sig_ok)[0]
        falloff = None
        if len(measured):
            q_nm = pred.resolution[measured].to(excess.dtype) * A_INV_TO_NM_INV
            falloff = falloff_resolution_limit(
                q_nm,
                intensity[measured] / sigma[measured],
                target=self.integrate.resolution_isigma,
                nbins=self.integrate.resolution_nbins,
                min_refl=self.integrate.resolution_min_refl,
            )
        result.falloff_limit = falloff
        drl = None
        if (
            peak_res_nm is not None
            and result.indexed_mask.shape == peak_res_nm.shape
            and len(indexed)
        ):
            # second-highest peak: one chance-indexed hot pixel cannot set the limit
            top = torch.sort(peak_res_nm[indexed.to(peak_res_nm.device)]).values
            drl = float(top[-min(2, len(top))])
        if drl is not None and falloff is not None:
            drl = max(drl, falloff)
        elif drl is None:
            drl = falloff
        if drl is None:
            drl = float("inf")
        result.diffraction_limit = drl
        # a real lattice also carries signal where no found peak explains it
        explained = torch.zeros_like(sig_ok)
        if len(result.positions):
            near = torch.cdist(positions, result.positions.to(positions))
            explained = near.min(1).values < EXPLAINED_RADIUS_PX
        inner = sig_ok & ~explained
        inner &= pred.resolution.to(excess.dtype) * A_INV_TO_NM_INV <= drl
        result.enrich_p = max(
            result.enrich_p, unexplained_signal_p(intensity, sigma, inner)
        )
        if enrich_alpha is not None and result.enrich_p > enrich_alpha:
            return
        if self._profile_acc is not None:
            self._stack_profiles(excess, var, valid_mask, positions, pred)
        # Rocking width (A^-1) at the resolution limit, else at the median peak |q|
        if drl is not None and math.isfinite(drl) and drl > 0.0:
            q_rep = drl / A_INV_TO_NM_INV
        elif peak_res_nm is not None:
            q_rep = float(peak_res_nm.median()) / A_INV_TO_NM_INV
        else:
            q_rep = 0.0
        result.profile_radius = (
            r_size
            + 0.5 * eta * q_rep
            + 0.5 * wavelength * self.integrate.bandwidth * q_rep * q_rep
        )
        # a disk with no usable pixel (sigma 0) is kept, flagged, for the database
        stored = torch.isfinite(sigma)
        keep = torch.where(stored)[0]
        result.predicted_hkl = pred.hkl[keep]
        result.predicted_positions = positions[keep]
        result.predicted_intensities = intensity[keep]
        result.predicted_sigmas = sigma[keep]
        result.predicted_peak = peak[keep]
        result.predicted_background = background[keep]
        result.predicted_n_pixels = n_pix[keep]
        result.predicted_bg_model = bg_model[keep]
        result.predicted_bg_model_var = bg_var[keep]
        result.predicted_n_pixels_total = n_total[keep]
        result.predicted_n_masked = n_masked[keep]
        result.predicted_model_var = model_var[keep]
        result.predicted_model_var_photon = model_var_photon[keep]
        result._integration_positions = positions
        result._integration_radius = torch.as_tensor(
            radii[0], dtype=positions.dtype, device=positions.device
        ).expand(len(positions))
        result._integration_valid = stored
