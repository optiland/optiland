from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.paraxial import Paraxial
from optiland.samples.eyepieces import EyepieceErfle
from optiland.samples.infrared import InfraredTriplet, InfraredTripletF4
from optiland.samples.miscellaneous import NavarroWideAngleEye
from optiland.samples.objectives import (
    CookeTriplet,
    DoubleGauss,
    HeliarLens,
    LensWithFieldCorrector,
    ObjectiveUS008879901,
    PetzvalLens,
    ReverseTelephoto,
    Telephoto,
    TelescopeObjective48Inch,
    TessarLens,
    TripletTelescopeObjective,
)
from optiland.samples.simple import (
    CementedAchromat,
    Edmund_49_847,
    SingletStopSurf2,
    TelescopeDoublet,
)
from optiland.samples.telescopes import HubbleTelescope
from optiland.surfaces.object_surface import ObjectSurface

from .utils import assert_allclose

# TODO: add tests for non-air object and image spaces


class Lens:
    """Base class to calculate paraxial properties. Formulas from Fundamentals Of
    Optics, Jenkins & White, 4th ed, Ch. 5.6. Note that a Gaussian coordinate system is
    used in the source. Variables n1, n2 and n3 are n, n' and n'' in the source, and
    stand for the refractive index in the object, lens, and image media, respectively.
    P, P1 and P2 are powers, not principal planes, as per source."""

    n1: float
    n2: float
    n3: float
    d: float

    @property
    def P1(self):
        raise NotImplementedError

    @property
    def P2(self):
        raise NotImplementedError

    @property
    def P(self) -> float:
        return self.P1 + self.P2 - self.d / self.n2 * self.P1 * self.P2

    @property
    def F1(self) -> float:
        return -self.n1 / self.P * (1 - self.d / self.n2 * self.P2)

    @property
    def F2(self) -> float:
        return self.n3 / self.P * (1 - self.d / self.n2 * self.P1)

    @property
    def f1(self) -> float:
        return (
            -self.n1 / self.P
        )  # Swapped sign wrt source. Reason: use cartesian coordinates

    @property
    def f2(self) -> float:
        return self.n3 / self.P

    @property
    def PP1(self) -> float:
        """Principal plane. IN J&W defined wrt first lens surface"""
        return self.n1 / self.P * self.d / self.n2 * self.P2

    @property
    def PP2(self) -> float:
        """Principal plane. IN J&W defined wrt last lens surface"""
        return -self.n3 / self.P * self.d / self.n2 * self.P1


class ThickLens(Lens):
    """Calculate the properties of an immersed thick lens made of two spherical surfaces with radii
    r1 and r2, a distance d apart."""

    r1: float
    r2: float

    def __init__(
        self, n1: float, n2: float, n3: float, r1: float, r2: float, d: float
    ) -> None:
        self.n1, self.n2, self.n3 = n1, n2, n3
        self.r1, self.r2 = r1, r2
        self.d = d

    @property
    def P1(self) -> float:
        return (self.n2 - self.n1) / self.r1

    @property
    def P2(self) -> float:
        return (self.n3 - self.n2) / self.r2


class CompoundLens(Lens):
    """Calculate the properties of a system of two immersed thin lenses with focal lengths
    f1 and f2, a distance d apart. The focal lengths are the equivalent in air, and the
    actual focal lengths will be adjusted according to immersion."""

    _f1: float
    _f2: float

    def __init__(
        self, n1: float, n2: float, n3: float, f1: float, f2: float, d: float
    ) -> None:
        self.n1, self.n2, self.n3 = n1, n2, n3
        self._f1, self._f2 = f1, f2
        self.d = d

    @property
    def P1(self) -> float:
        return 1 / self._f1

    @property
    def P2(self) -> float:
        return 1 / self._f2


class Mirror:
    """Simple class to describe a mirror, uses sign convention as in JAMES P. C.
    SOUTHALL, MIRRORS, PRISMS AND LENSES, THE MACMILLAN COMPANY, 1918"""

    r: float

    def __init__(self, r: float, n: float) -> None:
        self.r = r
        self.n = n

    @property
    def P(self) -> float:
        # Sign convention as in source
        return -2 * self.n / self.r


class ThickMirror:
    """Class to describe a 'Thick Mirror', a mirror with a lens in front of it. The
    light passes back and forth through the lens after reflecting in the mirror. The
    formula for the effective power of the system is described in JAMES P. C. SOUTHALL,
    MIRRORS, PRISMS AND LENSES, THE MACMILLAN COMPANY, 1918, p. 379."""

    lens: ThickLens
    mirror: Mirror

    def __init__(self, lens: ThickLens, mirror: Mirror, d: float) -> None:
        self.lens = lens
        self.mirror = mirror
        self.d = d

    @property
    def _c(self) -> float:
        return (self.d - self.lens.PP2) / self.lens.n3

    @property
    def P(self) -> float:
        c = self._c
        P1 = self.lens.P
        P2 = self.mirror.P
        return (1 - c * P1) * (2 * P1 + P2 - c * P1 * P2)


def get_optic_data():
    return [
        (
            EyepieceErfle,
            {
                "f1": -79.68780891169393,
                "f2": 79.68780891169399,
                "F1": -18.953576951285132,
                "F2": 0.41237074219460346,
                "P1": 60.734231960408806,
                "P2": -79.2754381694994,
                "P1anti": -98.64138586297906,
                "P2anti": 80.10017965388859,
                "N1": 60.73423196040886,
                "N2": -79.27543816949935,
                "N1anti": -98.64138586297912,
                "N2anti": 80.10017965388853,
                "EPL": 0.0,
                "EPD": 4.0,
                "XPL": -334.6244882880523,
                "XPD": 16.81747125970136,
                "FNO": 19.921952227923498,
                "invariant": -0.7279404685324046,
            },
        ),
        (
            HubbleTelescope,
            {
                "f1": -57600.08099840297,
                "f2": 57600.080998403595,
                "F1": -471891.9369498712,
                "F2": 0.016864237529848742,
                "P1": -414291.8559514682,
                "P2": -57600.06413416607,
                "P1anti": -529492.0179482742,
                "P2anti": 57600.09786264112,
                "N1": -414291.8559514676,
                "N2": -57600.06413416545,
                "N1anti": -529492.0179482747,
                "N2anti": 57600.0978626405,
                "EPL": 4910.01016,
                "EPD": 2400,
                "XPL": -6958.363551642134,
                "XPD": 289.93210961932573,
                "FNO": 24.000033749334833,
                "invariant": -3.1415998309883313,
            },
        ),
        (
            InfraredTriplet,
            {
                "f1": -10.002605806173715,
                "f2": 10.002605806173719,
                "F1": -1.5280656498833074,
                "F2": 0.007908340354459628,
                "P1": 8.474540156290407,
                "P2": -9.994697465819259,
                "P1anti": -11.530671456057023,
                "P2anti": 10.010514146528179,
                "N1": 8.474540156290411,
                "N2": -9.994697465819257,
                "N1anti": -11.530671456057027,
                "N2anti": 10.010514146528175,
                "EPL": 0.0,
                "EPD": 5.001302903086859,
                "XPL": -65.46841652915609,
                "XPD": 32.73816243475526,
                "FNO": 2,
                "invariant": -0.17486258378834374,
            },
        ),
        (
            InfraredTripletF4,
            {
                "f1": -3.978671113840911,
                "f2": 3.978671113840912,
                "F1": -1.152309312063933,
                "F2": -0.028193159257657953,
                "P1": 2.8263618017769785,
                "P2": -4.00686427309857,
                "P1anti": -5.130980425904844,
                "P2anti": 3.950477954583254,
                "N1": 2.8263618017769794,
                "N2": -4.006864273098569,
                "N1anti": -5.130980425904845,
                "N2anti": 3.950477954583253,
                "EPL": 0.3429040402261547,
                "EPD": 0.994667778460228,
                "XPL": -10.615193207021356,
                "XPD": 2.6467500119409237,
                "FNO": 4,
                "invariant": -0.0304182437549445,
            },
        ),
        (
            Edmund_49_847,
            {
                "f1": -25.397595913429043,
                "f2": 25.397595913429043,
                "F1": -25.397595913429043,
                "F2": -0.004588085333006088,
                "P1": 0.0,
                "P2": -25.402183998762048,
                "P1anti": -50.79519182685809,
                "P2anti": 25.39300782809604,
                "N1": 0.0,
                "N2": -25.402183998762048,
                "N1anti": -50.79519182685809,
                "N2anti": 25.39300782809604,
                "EPL": 0.0,
                "EPD": 25.4,
                "XPL": -25.402183998762045,
                "XPD": 25.4,
                "FNO": 0.9999053509224033,
                "invariant": -3.1664656361083945,
            },
        ),
        (
            SingletStopSurf2,
            {
                "f1": -101.5018259488552,
                "f2": 101.50182594885518,
                "F1": -102.13671549195077,
                "F2": 2.2556217861906513,
                "P1": -0.6348895430955679,
                "P2": -99.24620416266454,
                "P1anti": -203.63854144080597,
                "P2anti": 103.75744773504583,
                "N1": -0.6348895430955821,
                "N2": -99.24620416266455,
                "N1anti": -203.63854144080597,
                "N2anti": 103.75744773504584,
                "EPL": 6.318809406260012,
                "EPD": 25.0,
                "XPL": -92.7383463,
                "XPD": 23.39710817962435,
                "FNO": 4.060073037954208,
                "invariant": -1.0936082940740497,
            },
        ),
        (
            TelescopeDoublet,
            {
                "f1": -48.01075268520558,
                "f2": 48.01075268520557,
                "F1": -47.80852706120782,
                "F2": -5.330264306069928e-15,
                "P1": 0.20222562399776223,
                "P2": -48.010752685205574,
                "P1anti": -95.8192797464134,
                "P2anti": 48.01075268520556,
                "N1": 0.20222562399774802,
                "N2": -48.01075268520558,
                "N1anti": -95.81927974641339,
                "N2anti": 48.010752685205574,
                "EPL": 0.0,
                "EPD": 6.001344085650696,
                "XPL": -48.21383370478891,
                "XPD": 6.026729213098612,
                "FNO": 8.0,
                "invariant": -0.05237692533580375,
            },
        ),
        (
            CementedAchromat,
            {
                "f1": -20.005995274922704,
                "f2": 20.005995274922707,
                "F1": -19.932205229642438,
                "F2": 2.221111658476128e-15,
                "P1": 0.07379004528026556,
                "P2": -20.005995274922704,
                "P1anti": -39.938200504565145,
                "P2anti": 20.00599527492271,
                "N1": 0.07379004528026911,
                "N2": -20.0059952749227,
                "N1anti": -39.938200504565145,
                "N2anti": 20.005995274922707,
                "EPL": 0.0,
                "EPD": 3.3343325458204514,
                "XPL": -20.080058494732317,
                "XPD": 3.3466764157887203,
                "FNO": 6,
                "invariant": -0.14585814909241152,
            },
        ),
        (
            TripletTelescopeObjective,
            {
                "f1": -100.00126142179896,
                "f2": 100.00126142179887,
                "F1": -115.31444160788848,
                "F2": 0.0015145573975955757,
                "P1": -15.313180186089525,
                "P2": -99.99974686440127,
                "P1anti": -215.31570302968743,
                "P2anti": 100.00277597919647,
                "N1": -15.31318018608961,
                "N2": -99.99974686440136,
                "N1anti": -215.31570302968737,
                "N2anti": 100.00277597919656,
                "EPL": 0.0,
                "EPD": 35.714736222071025,
                "XPL": -86.72008029674481,
                "XPD": 30.97199816219372,
                "FNO": 2.8,
                "invariant": -0.3117015198252071,
            },
        ),
        (
            CookeTriplet,
            {
                "f1": -49.99978307143189,
                "f2": 49.9997830714319,
                "F1": -37.345672974426165,
                "F2": 0.20707755895880453,
                "P1": 12.654110097005727,
                "P2": -49.79270551247309,
                "P1anti": -87.34545604585806,
                "P2anti": 50.20686063039071,
                "N1": 12.654110097005734,
                "N2": -49.792705512473084,
                "N1anti": -87.34545604585807,
                "N2anti": 50.20686063039069,
                "EPL": 11.512158673746795,
                "EPD": 10,
                "XPL": -50.961347703805274,
                "XPD": 10.233729452318345,
                "FNO": 4.99997830714319,
                "invariant": -1.8198511713310106,
            },
        ),
        (
            DoubleGauss,
            {
                "f1": -100.00374787083722,
                "f2": 100.00374787083722,
                "F1": -29.32075813267318,
                "F2": 1.0239192327178702e-05,
                "P1": 70.68298973816404,
                "P2": -100.0037376316449,
                "P1anti": -129.3245060035104,
                "P2anti": 100.00375811002954,
                "N1": 70.68298973816404,
                "N2": -100.00373763164488,
                "N1anti": -129.3245060035104,
                "N2anti": 100.00375811002954,
                "EPL": 57.911999997719626,
                "EPD": 20.000749574167443,
                "XPL": -114.64441695254197,
                "XPD": 22.928885438346853,
                "FNO": 5,
                "invariant": -2.4933734733468826,
            },
        ),
        (
            ReverseTelephoto,
            {
                "f1": -2.0052402707991126,
                "f2": 2.005240270799113,
                "F1": 0.04272711870891329,
                "F2": 0.023698437250481586,
                "P1": 2.0479673895080257,
                "P2": -1.9815418335486314,
                "P1anti": -1.9625131520901993,
                "P2anti": 2.0289387080495946,
                "N1": 2.047967389508026,
                "N2": -1.981541833548631,
                "N1anti": -1.9625131520901997,
                "N2anti": 2.028938708049594,
                "EPL": 1.3489734720774773,
                "EPD": 0.3,
                "XPL": -3.0545788978518327,
                "XPD": 0.46053493637581644,
                "FNO": 6.6841342359970435,
                "invariant": -0.08660254037844384,
            },
        ),
        (
            ObjectiveUS008879901,
            {
                "f1": -35.97568215109414,
                "f2": 35.97568215109414,
                "F1": 29.11251211499461,
                "F2": 0.3439121552801502,
                "P1": 65.08819426608875,
                "P2": -35.63176999581399,
                "P1anti": -6.8631700360995325,
                "P2anti": 36.31959430637429,
                "N1": 65.08819426608875,
                "N2": -35.63176999581399,
                "N1anti": -6.8631700360995325,
                "N2anti": 36.31959430637429,
                "EPL": 34.093405743879785,
                "EPD": 17.98784107554707,
                "XPL": -259.49895996127134,
                "XPD": 129.9214360582758,
                "FNO": 2.0,
                "invariant": -1.7189360314692992,
            },
        ),
        (
            TelescopeObjective48Inch,
            {
                "f1": -47.98450947876417,
                "f2": 47.98450947876408,
                "F1": -47.99503719652021,
                "F2": -0.008907690997738572,
                "P1": -0.010527717756041,
                "P2": -47.99341716976182,
                "P1anti": -95.97954667528438,
                "P2anti": 47.975601787766344,
                "N1": -0.010527717756126265,
                "N2": -47.99341716976191,
                "N1anti": -95.9795466752843,
                "N2anti": 47.97560178776643,
                "EPL": 0.5182309943090306,
                "EPD": 7.99741824646068,
                "XPL": -47.47042153625261,
                "XPD": 7.9102523075424775,
                "FNO": 6,
                "invariant": -0.7050803064305989,
            },
        ),
        (
            HeliarLens,
            {
                "f1": -10.006529335414514,
                "f2": 10.006529335414516,
                "F1": -7.951972858123898,
                "F2": 0.014434232832484266,
                "P1": 2.0545564772906166,
                "P2": -9.992095102582033,
                "P1anti": -17.95850219353841,
                "P2anti": 10.020963568247,
                "N1": 2.0545564772906184,
                "N2": -9.99209510258203,
                "N1anti": -17.958502193538415,
                "N2anti": 10.020963568246998,
                "EPL": 2.396910654734009,
                "EPD": 2.001305867082903,
                "XPL": -9.661066435051593,
                "XPD": 1.935100133576815,
                "FNO": 5,
                "invariant": -0.17644211050843242,
            },
        ),
        (
            TessarLens,
            {
                "f1": -3.9977777470211935,
                "f2": 3.9977777470211935,
                "F1": -3.4047630367687556,
                "F2": 0.016255381553407968,
                "P1": 0.5930147102524379,
                "P2": -3.9815223654677854,
                "P1anti": -7.402540783789949,
                "P2anti": 4.014033128574601,
                "N1": 0.5930147102524379,
                "N2": -3.981522365467785,
                "N1anti": -7.402540783789949,
                "N2anti": 4.014033128574601,
                "EPL": 0.6587555774251294,
                "EPD": 0.8883950548935986,
                "XPL": -3.9168450744779424,
                "XPD": 0.8740223235625226,
                "FNO": 4.5,
                "invariant": -0.1660786501773892,
            },
        ),
        (
            LensWithFieldCorrector,
            {
                "f1": -127.05805143206146,
                "f2": 127.0580514320616,
                "F1": -130.3393318072395,
                "F2": 0.30352823524105277,
                "P1": -3.281280375178028,
                "P2": -126.75452319682056,
                "P1anti": -257.39738323930095,
                "P2anti": 127.36157966730265,
                "N1": -3.281280375177886,
                "N2": -126.75452319682043,
                "N1anti": -257.3973832393011,
                "N2anti": 127.36157966730251,
                "EPL": 25.92650579168234,
                "EPD": 36.30230040916046,
                "XPL": -103.0059902223222,
                "XPD": 29.51700527358951,
                "FNO": 3.5,
                "invariant": -3.0863326731201335,
            },
        ),
        (
            PetzvalLens,
            {
                "f1": -50.58453173454361,
                "f2": 50.584531734543596,
                "F1": -56.92942085724116,
                "F2": 0.23541781883782253,
                "P1": -6.344889122697552,
                "P2": -50.34911391570577,
                "P1anti": -107.51395259178477,
                "P2anti": 50.81994955338142,
                "N1": -6.344889122697566,
                "N2": -50.34911391570579,
                "N1anti": -107.51395259178476,
                "N2anti": 50.819949553381434,
                "EPL": 16.62941090841462,
                "EPD": 36.13180838181685,
                "XPL": -34.550273978917666,
                "XPD": 24.846922712682495,
                "FNO": 1.4,
                "invariant": -2.218214113394635,
            },
        ),
        (
            Telephoto,
            {
                "f1": -127.01660113786153,
                "f2": 127.01660113786154,
                "F1": -165.12532147743212,
                "F2": 0.42421943964553055,
                "P1": -38.108720339570596,
                "P2": -126.59238169821602,
                "P1anti": -292.14192261529365,
                "P2anti": 127.44082057750707,
                "N1": -38.10872033957058,
                "N2": -126.59238169821599,
                "N1anti": -292.14192261529365,
                "N2anti": 127.44082057750705,
                "EPL": 7.783812370889942,
                "EPD": 22.681535917475276,
                "XPL": -92.880377058807,
                "XPD": 16.661535089009377,
                "FNO": 5.6,
                "invariant": -1.999683373079509,
            },
        ),
        (
            NavarroWideAngleEye,
            {
                "f1": -16.46790413205317,
                "f2": 22.029115357447527,
                "F1": -14.885414454279617,
                "F2": 1.3739473936281545e-05,
                "P1": 1.5824896777735535,
                "P2": -22.02910161797359,
                "P1anti": -31.35331858633279,
                "P2anti": 22.029129096921462,
                "N1": 7.143700903167909,
                "N2": -16.467890392579235,
                "N1anti": -36.91452981172714,
                "N2anti": 16.467917871527106,
                "EPL": 3.0400955345639176,
                "EPD": 3.4002184,
                "XPL": -20.237812690355327,
                "XPD": 3.123730964467005,
                "FNO": 6.47873542,
                "invariant": -2.944675511067751,  # TODO: check this value with literature
            },
        ),
    ]


@pytest.fixture
def optic_and_values(set_test_backend, request):
    cls, values = request.param
    return cls(), values


def test_paraxial_init(set_test_backend):
    optic = Optic()  # Create a dummy Optic object
    paraxial = Paraxial(optic)

    assert paraxial.optic == optic
    assert paraxial.surfaces == optic.surfaces


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_f1(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.f1(), values["f1"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_f2(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.f2(), values["f2"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_F1(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.F1(), values["F1"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_F2(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.F2(), values["F2"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_P1(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.P1(), values["P1"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_P2(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.P2(), values["P2"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_P1anti(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.P1anti(), values["P1anti"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_P2anti(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.P2anti(), values["P2anti"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_N1(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.N1(), values["N1"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_N2(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.N2(), values["N2"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_EPL(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.EPL(), values["EPL"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_EPD(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.EPD(), values["EPD"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_XPL(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.XPL(), values["XPL"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_XPD(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.XPD(), values["XPD"])


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_FNO(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.FNO(), values["FNO"])


def _singlet_with_flat_mirrors(num_mirrors, radius=50.0):
    """A symmetric N-BK7 singlet (biconvex, or biconcave if ``radius`` is
    negative) with ``EPD = 10``, followed by flat mirrors at normal incidence."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=radius, thickness=5, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-radius, thickness=30)
    direction = 1
    for k in range(num_mirrors):
        direction = -direction
        lens.surfaces.add(
            index=3 + k, radius=be.inf, thickness=direction * 20, material="mirror"
        )
    lens.surfaces.add(index=3 + num_mirrors)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


@pytest.mark.parametrize("num_mirrors", [1, 2, 3])
def test_FNO_is_unchanged_by_flat_mirrors(num_mirrors, set_test_backend):
    """Folding the path does not change the F-number, although f2 changes sign
    with every reflection."""
    straight = _singlet_with_flat_mirrors(0)
    folded = _singlet_with_flat_mirrors(num_mirrors)

    assert_allclose(folded.paraxial.f2(), (-1) ** num_mirrors * straight.paraxial.f2())
    assert_allclose(folded.paraxial.FNO(), straight.paraxial.FNO())


def test_FNO_is_positive_for_a_concave_mirror(set_test_backend):
    """A paraboloid of 200 mm focal length with a 25 mm pupil is f/8, not f/-8."""
    mirror = Optic()
    mirror.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    mirror.surfaces.add(
        index=1, radius=-400, thickness=-200, conic=-1, material="mirror", is_stop=True
    )
    mirror.surfaces.add(index=2)
    mirror.set_aperture(aperture_type="EPD", value=25)
    mirror.fields.set_type(field_type="angle")
    mirror.fields.add(y=0)
    mirror.wavelengths.add(value=0.55, is_primary=True)

    assert_allclose(mirror.paraxial.f2(), -200.0)
    assert_allclose(mirror.paraxial.FNO(), 8.0)


def test_FNO_is_positive_for_a_diverging_lens(set_test_backend):
    """The value that, set as ``imageFNO``, gives back the same pupil."""
    lens = _singlet_with_flat_mirrors(0, radius=-50.0)
    f2 = lens.paraxial.f2()

    assert be.to_numpy(f2) < 0
    assert_allclose(lens.paraxial.FNO(), -f2 / 10)


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_calculate_invariant(optic_and_values):
    optic_instance, values = optic_and_values
    assert_allclose(optic_instance.paraxial.invariant(), values["invariant"])


def test_EPD_float_by_stop_size_finite(set_test_backend):
    lens = Optic()

    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(index=1, radius=22.01359, thickness=3.25896, material="SK16")
    lens.surfaces.add(index=2, radius=-435.76044, thickness=6.00755)
    lens.surfaces.add(
        index=3,
        radius=-22.21328,
        thickness=0.99997,
        material=("F2", "schott"),
    )
    lens.surfaces.add(index=4, radius=20.29192, thickness=4.75041, is_stop=True)
    lens.surfaces.add(index=5, radius=79.68360, thickness=2.95208, material="SK16")
    lens.surfaces.add(index=6, radius=-18.39533, thickness=42.20778)
    lens.surfaces.add(index=7)

    lens.set_aperture(aperture_type="float_by_stop_size", value=7.6)

    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=14)
    lens.fields.add(y=20)

    lens.wavelengths.add(value=0.48)
    lens.wavelengths.add(value=0.55, is_primary=True)
    lens.wavelengths.add(value=0.65)

    assert_allclose(lens.paraxial.EPD(), 9.997764563903155)


def test_EPD_float_by_stop_size_infinite(set_test_backend):
    lens = Optic()

    lens.surfaces.add(index=0, radius=be.inf, thickness=10_000)
    lens.surfaces.add(index=1, radius=22.01359, thickness=3.25896, material="SK16")
    lens.surfaces.add(index=2, radius=-435.76044, thickness=6.00755)
    lens.surfaces.add(
        index=3,
        radius=-22.21328,
        thickness=0.99997,
        material=("F2", "schott"),
    )
    lens.surfaces.add(index=4, radius=20.29192, thickness=4.75041, is_stop=True)
    lens.surfaces.add(index=5, radius=79.68360, thickness=2.95208, material="SK16")
    lens.surfaces.add(index=6, radius=-18.39533, thickness=42.20778)
    lens.surfaces.add(index=7)

    lens.set_aperture(aperture_type="float_by_stop_size", value=7.6)

    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=14)
    lens.fields.add(y=20)

    lens.wavelengths.add(value=0.48)
    lens.wavelengths.add(value=0.55, is_primary=True)
    lens.wavelengths.add(value=0.65)

    assert_allclose(lens.paraxial.EPD(), 9.997764563903152)


def test_negative_lens():
    """A simple test to ensure negative paraxial lenses are handled correctly"""
    lens = Optic()

    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1, surface_type="paraxial", f=-50.0, thickness=0.0, is_stop=True
    )
    lens.surfaces.add(index=2)
    lens.set_aperture(aperture_type="float_by_stop_size", value=5)
    lens.wavelengths.add(value=0.55, is_primary=True)
    assert_allclose(
        [
            lens.paraxial.f1(),
            lens.paraxial.f2(),
            lens.paraxial.F1(),
            lens.paraxial.F2(),
            lens.paraxial.P1(),
            lens.paraxial.P2(),
        ],
        [50.0, -50.0, 50.0, -50, 0.0, 0.0],
    )


@pytest.mark.parametrize("n1", [1.0, 1.33])
@pytest.mark.parametrize("n2", [1.5, 1.8])
@pytest.mark.parametrize("n3", [1.33, 1.5, 1.0])
@pytest.mark.parametrize("r1", [50, -75])
@pytest.mark.parametrize("r2", [-100, 225])
@pytest.mark.parametrize("d", [0.0, 1.0, 2.0, 5.0, 10.0, 100.0])
def test_thick_lens(n1, n2, n3, r1, r2, d, set_test_backend):
    lens = Optic()
    lens.surfaces.add(
        index=0, radius=be.inf, thickness=be.inf, material=IdealMaterial(n1)
    )
    lens.surfaces.add(
        index=1, radius=r1, thickness=d, material=IdealMaterial(n2), is_stop=True
    )
    lens.surfaces.add(
        index=2, radius=r2, thickness=0.0, material=IdealMaterial(n3), is_stop=False
    )
    lens.surfaces.add(index=3, material=IdealMaterial(n3))
    lens.wavelengths.add(value=0.55, is_primary=True)
    lens.fields.add(y=0)
    lens.fields.set_type(field_type="angle")
    lens.set_aperture(aperture_type="float_by_stop_size", value=5)
    px = lens.paraxial
    tl = ThickLens(n1, n2, n3, r1, r2, d)
    assert_allclose(
        [tl.F1, tl.F2, tl.f1, tl.f2, tl.PP1, tl.PP2],
        [px.F1(), px.F2(), px.f1(), px.f2(), px.P1(), px.P2()],
    )


@pytest.mark.parametrize("n1", [1.0, 1.33])
@pytest.mark.parametrize("n2", [1.0, 1.2])
@pytest.mark.parametrize("n3", [1.0, 1.5])
@pytest.mark.parametrize("f1", [50.0, -75.0])
@pytest.mark.parametrize("f2", [-100.0, 225.0])
@pytest.mark.parametrize("d", [0.0, 1.0, 2.0, 5.0, 10.0, 100.0])
def test_compound_lens(n1, n2, n3, f1, f2, d, set_test_backend):
    cl = CompoundLens(n1, n2, n3, f1, f2, d)
    lens = Optic()
    lens.surfaces.add(
        index=0, radius=be.inf, thickness=be.inf, material=IdealMaterial(n1)
    )
    lens.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=f1,
        thickness=d,
        material=IdealMaterial(n2),
        is_stop=True,
    )
    lens.surfaces.add(
        index=2,
        surface_type="paraxial",
        f=f2,
        thickness=0.0,
        material=IdealMaterial(n3),
        is_stop=False,
    )
    lens.surfaces.add(index=3, material=IdealMaterial(n3))
    lens.wavelengths.add(value=0.55, is_primary=True)
    lens.fields.add(y=0)
    lens.fields.set_type(field_type="angle")
    lens.set_aperture(aperture_type="float_by_stop_size", value=5)
    px = lens.paraxial
    assert_allclose(
        [cl.F1, cl.F2, cl.f1, cl.f2, cl.PP1, cl.PP2],
        [px.F1(), px.F2(), px.f1(), px.f2(), px.P1(), px.P2()],
    )


@pytest.mark.parametrize("n1", [1.0, 1.33])
@pytest.mark.parametrize("n2", [1.5, 2.0])
@pytest.mark.parametrize("n3", [1.0, 1.33])
@pytest.mark.parametrize("r1", [100, -50])
@pytest.mark.parametrize("r2", [50, -100])
@pytest.mark.parametrize("rm", [250, -100])
@pytest.mark.parametrize("d1", [1.0, 5.0])
@pytest.mark.parametrize("d2", [5.0, 10])
def test_thick_mirror(n1, n2, n3, r1, r2, rm, d1, d2):
    thick_lens = ThickLens(n1, n2, n3, r1, r2, d1)
    mirror = Mirror(rm, n3)
    thick_mirror = ThickMirror(thick_lens, mirror, d2)
    lens = Optic()

    lens.surfaces.add(
        index=0, radius=be.inf, thickness=be.inf, material=IdealMaterial(n1)
    )
    lens.surfaces.add(
        index=1, radius=r1, thickness=d1, is_stop=True, material=IdealMaterial(n2)
    )
    lens.surfaces.add(
        index=2, radius=r2, thickness=d2, is_stop=False, material=IdealMaterial(n3)
    )
    lens.surfaces.add(
        index=3, radius=rm, thickness=-d2, is_stop=False, material="mirror"
    )
    lens.surfaces.add(
        index=4, radius=r2, thickness=-d1, is_stop=False, material=IdealMaterial(n2)
    )
    lens.surfaces.add(
        index=5, radius=r1, thickness=0.0, is_stop=False, material=IdealMaterial(n1)
    )
    lens.surfaces.add(index=lens.surfaces.num_surfaces, material=IdealMaterial(n1))
    lens.set_aperture(aperture_type="float_by_stop_size", value=5)
    lens.fields.add(0.0)
    lens.fields.set_type("angle")
    lens.wavelengths.add(value=0.55, is_primary=True)

    # Adjust sign to account for sign convention in source:
    assert -n1 / thick_mirror.P == pytest.approx(lens.paraxial.f2())


@pytest.mark.parametrize("n1", [1.0, 1.33])
@pytest.mark.parametrize("n2", [1.0, 1.2])
@pytest.mark.parametrize("f", [50.0, -75.0, -100.0, 225.0])
@pytest.mark.parametrize("d", [0.0, 1.0, 2.0, 5.0, 10.0, 100.0])
def test_mirrored_lens(n1, n2, f, d, set_test_backend):
    """Test to ensure that a lens system consisting of a paraxial lens and mirror yield
    the same results as an unfolded lens system, with the exception of sign swaps"""
    cl = CompoundLens(n1, n2, n1, f, f, 2 * d)
    lens = Optic()
    lens.surfaces.add(
        index=0, radius=be.inf, thickness=be.inf, material=IdealMaterial(n1)
    )
    lens.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=f,
        thickness=d,
        material=IdealMaterial(n2),
        is_stop=True,
    )
    lens.surfaces.add(
        index=2,
        surface_type="paraxial",
        material="mirror",
        f=be.inf,
        thickness=-d,
        is_stop=False,
    )
    lens.surfaces.add(
        index=3,
        surface_type="paraxial",
        f=f,
        thickness=0.0,
        material=IdealMaterial(n1),
        is_stop=False,
    )

    lens.surfaces.add(index=4, material=IdealMaterial(n1))
    lens.wavelengths.add(value=0.55, is_primary=True)
    lens.fields.add(y=0)
    lens.fields.set_type(field_type="angle")
    lens.set_aperture(aperture_type="float_by_stop_size", value=5)
    px = lens.paraxial
    assert_allclose(
        [cl.f1, cl.F1, cl.PP1, cl.f2, cl.F2, cl.PP2],
        [px.f1(), px.F1(), px.P1(), -px.f2(), -px.F2(), -px.P2()],
    )


def _get_paraxial_items(paraxial: Paraxial):
    return [getattr(paraxial, item)() for item in ("f1", "f2", "F1", "F2", "P1", "P2")]


@pytest.mark.parametrize(
    "paraxial_surfaces, real_surfaces",
    [
        (
            (  # Case 1: single mirror
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(2.0),
                },
                {
                    "surface_type": "paraxial",
                    "f": -50,
                    "is_stop": True,
                    "thickness": 0.0,
                    "material": "mirror",
                },
                {"material": IdealMaterial(2.0)},
            ),
            (
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(2.0),
                },
                {
                    "radius": -100.0,
                    "is_stop": True,
                    "thickness": 0.0,
                    "material": "mirror",
                },
                {"material": IdealMaterial(2.0)},
            ),
        ),
        (
            (  # Case 2: Backward propagation through paraxial surface
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(1.5),
                },
                {
                    "surface_type": "paraxial",
                    "f": 50,
                    "is_stop": True,
                    "thickness": 10.0,
                    "material": IdealMaterial(2.0),
                },
                {
                    "surface_type": "paraxial",
                    "f": be.inf,
                    "is_stop": False,
                    "thickness": -10.0,
                    "material": "mirror",
                },
                {
                    "surface_type": "paraxial",
                    "f": 50,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(1.5),
                },
                {"material": IdealMaterial(1.5)},
            ),
            (
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(1.5),
                },
                {
                    "radius": 100,
                    "is_stop": True,
                    "thickness": 0.0,
                    "material": IdealMaterial(2.5),
                },
                {
                    "radius": -50,
                    "is_stop": True,
                    "thickness": 10.0,
                    "material": IdealMaterial(2.0),
                },
                {
                    "radius": be.inf,
                    "is_stop": False,
                    "thickness": -10.0,
                    "material": "mirror",
                },
                {
                    "radius": -50,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(2.5),
                },
                {
                    "radius": 100,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(1.5),
                },
                {"material": IdealMaterial(1.5)},
            ),
        ),
        (
            (  # Case 3: Case 2 with opposite focal lengths
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(1.5),
                },
                {
                    "surface_type": "paraxial",
                    "f": -50,
                    "is_stop": True,
                    "thickness": 10.0,
                    "material": IdealMaterial(2.0),
                },
                {
                    "surface_type": "paraxial",
                    "f": be.inf,
                    "is_stop": False,
                    "thickness": -10.0,
                    "material": "mirror",
                },
                {
                    "surface_type": "paraxial",
                    "f": -50,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(1.5),
                },
                {"material": IdealMaterial(1.5)},
            ),
            (
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(1.5),
                },
                {
                    "radius": -100,
                    "is_stop": True,
                    "thickness": 0.0,
                    "material": IdealMaterial(2.5),
                },
                {
                    "radius": 50,
                    "is_stop": True,
                    "thickness": 10.0,
                    "material": IdealMaterial(2.0),
                },
                {
                    "radius": be.inf,
                    "is_stop": False,
                    "thickness": -10.0,
                    "material": "mirror",
                },
                {
                    "radius": 50,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(2.5),
                },
                {
                    "radius": -100,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(1.5),
                },
                {"material": IdealMaterial(1.5)},
            ),
        ),
        (
            (  # Case 3: Double paraxial mirror, one with glass substrate
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(1.0),
                },
                {
                    "surface_type": "paraxial",
                    "f": -50,
                    "is_stop": True,
                    "thickness": -20.0,
                    "material": "mirror",
                },
                {
                    "surface_type": "paraxial",
                    "f": be.inf,
                    "is_stop": False,
                    "thickness": -4.0,
                    "material": IdealMaterial(1.5),
                },
                {
                    "surface_type": "paraxial",
                    "f": 50.0,
                    "is_stop": False,
                    "thickness": 4,
                    "material": "mirror",
                },
                {
                    "surface_type": "paraxial",
                    "f": be.inf,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(1.0),
                },
                {"material": IdealMaterial(1.0)},
            ),
            (
                {
                    "radius": be.inf,
                    "thickness": be.inf,
                    "material": IdealMaterial(1.0),
                },
                {
                    "radius": -100,
                    "is_stop": True,
                    "thickness": -20.0,
                    "material": "mirror",
                },
                {
                    "radius": be.inf,
                    "is_stop": False,
                    "thickness": -4.0,
                    "material": IdealMaterial(1.5),
                },
                {
                    "radius": 100.0,
                    "is_stop": False,
                    "thickness": 4,
                    "material": "mirror",
                },
                {
                    "radius": be.inf,
                    "is_stop": False,
                    "thickness": 0.0,
                    "material": IdealMaterial(1.0),
                },
                {"material": IdealMaterial(1.0)},
            ),
        ),
    ],
)
def test_equivalence(paraxial_surfaces, real_surfaces, set_test_backend):
    paraxial_lens = Optic()

    for surface_args in paraxial_surfaces:
        paraxial_lens.surfaces.add(
            index=paraxial_lens.surfaces.num_surfaces, **surface_args
        )

    paraxial_lens.wavelengths.add(value=0.55, is_primary=True)
    paraxial_lens.fields.add(y=0)
    paraxial_lens.fields.set_type(field_type="angle")
    paraxial_lens.set_aperture(aperture_type="float_by_stop_size", value=5)

    real_lens = Optic()
    for surface_args in real_surfaces:
        real_lens.surfaces.add(index=real_lens.surfaces.num_surfaces, **surface_args)

    real_lens.wavelengths.add(value=0.55, is_primary=True)
    real_lens.fields.add(y=0)
    real_lens.fields.set_type(field_type="angle")
    real_lens.set_aperture(aperture_type="float_by_stop_size", value=5)

    assert_allclose(
        _get_paraxial_items(paraxial_lens.paraxial),
        _get_paraxial_items(real_lens.paraxial),
    )


def test_marginal_ray_without_object_surface_raises_descriptive_error(
    set_test_backend,
):
    lens = CookeTriplet()
    lens.surfaces.surfaces = [
        surface
        for surface in lens.surfaces.surfaces
        if not isinstance(surface, ObjectSurface)
    ]
    assert lens.object_surface is None

    with pytest.raises(ValueError, match="No object surface is defined"):
        lens.paraxial.marginal_ray()


def test_chief_ray_without_field_definition_raises_descriptive_error(set_test_backend):
    lens = CookeTriplet()
    lens.fields.field_definition = None

    with pytest.raises(ValueError, match="No field definition is set"):
        lens.paraxial.chief_ray()


def _air_spaced_singlet(n_lens=1.5, r1=50.0, r2=-50.0, d=5.0):
    """Build a singlet in air, for comparison against analytic formulas."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=r1, thickness=d, material=IdealMaterial(n=n_lens), is_stop=True
    )
    lens.surfaces.add(index=2, radius=r2, thickness=95.0)
    lens.surfaces.add(index=3)

    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.5876, is_primary=True)
    return lens


@pytest.mark.parametrize("optic_and_values", get_optic_data(), indirect=True)
def test_f2_range_over_full_system_matches_f2(optic_and_values):
    """The EFL of the complete surface range equals the system EFL."""
    optic_instance, values = optic_and_values
    last = optic_instance.surfaces.num_surfaces - 1
    assert_allclose(optic_instance.paraxial.f2_range(1, last), values["f2"])


def test_f2_range_single_element_matches_thick_lens(set_test_backend):
    """A lone thick element reproduces the Jenkins & White thick-lens EFL."""
    n_lens, r1, r2, d = 1.5, 50.0, -50.0, 5.0
    lens = _air_spaced_singlet(n_lens, r1, r2, d)

    expected = ThickLens(n1=1.0, n2=n_lens, n3=1.0, r1=r1, r2=r2, d=d).f2
    assert_allclose(lens.paraxial.f2_range(1, 2), expected)


def test_f2_range_element_within_system_matches_thick_lens(set_test_backend):
    """A group embedded in a larger system is evaluated in isolation."""
    lens = CookeTriplet()

    # First element of the triplet: surfaces 1 and 2, with air on both sides.
    n_lens = be.to_numpy(lens.surfaces[1].material_post.n(lens.primary_wavelength))
    radii = be.to_numpy(lens.surfaces.radii)
    positions = be.to_numpy(be.ravel(lens.surfaces.positions))

    expected = ThickLens(
        n1=1.0,
        n2=n_lens.item(),
        n3=1.0,
        r1=radii[1].item(),
        r2=radii[2].item(),
        d=(positions[2] - positions[1]).item(),
    ).f2
    assert_allclose(lens.paraxial.f2_range(1, 2), expected)


def test_f2_range_single_surface(set_test_backend):
    """A single refracting surface has an EFL of n' / power."""
    n_lens, r1 = 1.5, 50.0
    lens = _air_spaced_singlet(n_lens=n_lens, r1=r1)

    assert_allclose(lens.paraxial.f2_range(1, 1), n_lens / ((n_lens - 1.0) / r1))


def test_f2_range_is_not_a_decomposition_of_system_power(set_test_backend):
    """Group EFLs are computed in isolation, not by splitting system power."""
    lens = CookeTriplet()
    group_powers = sum(
        1.0 / float(be.to_numpy(lens.paraxial.f2_range(k, k + 1))) for k in (1, 3, 5)
    )
    system_power = 1.0 / float(be.to_numpy(lens.paraxial.f2()))

    # The group powers ignore the separations between the groups' principal
    # planes, so they must not be mistaken for the system power. Assert they
    # genuinely differ, so the documented caveat stays honest.
    assert abs(group_powers - system_power) > 1e-3


def test_f2_range_afocal_returns_inf(set_test_backend):
    """A range with no net power has an infinite EFL."""
    lens = _air_spaced_singlet()

    # Surface 3 is the flat image surface, with air on both sides.
    assert be.isinf(lens.paraxial.f2_range(3, 3))


def test_f2_range_paraxial_surface(set_test_backend):
    """Ideal (paraxial) surfaces report their own focal length."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1, surface_type="paraxial", f=-50.0, thickness=0.0, is_stop=True
    )
    lens.surfaces.add(index=2)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.5876, is_primary=True)

    assert_allclose(lens.paraxial.f2_range(1, 1), -50.0)


def test_f2_range_respects_wavelength(set_test_backend):
    """The wavelength argument selects the dispersion used for the group."""
    lens = CookeTriplet()
    blue = float(be.to_numpy(lens.paraxial.f2_range(1, 2, wavelength=0.4861)))
    red = float(be.to_numpy(lens.paraxial.f2_range(1, 2, wavelength=0.6563)))

    # Normal dispersion: the blue focal length is the shorter of the two.
    assert blue < red


def test_ray_transfer_matrix_determinant(set_test_backend):
    """det(M) equals n_before / n_after for a purely refractive range."""
    lens = CookeTriplet()
    matrix = be.to_numpy(lens.paraxial.ray_transfer_matrix(1, 6))
    n = be.to_numpy(lens.surfaces.n(lens.primary_wavelength))

    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    assert_allclose(determinant, n[0] / n[6])


def test_ray_transfer_matrix_composes(set_test_backend):
    """Splitting a range and re-composing it reproduces the whole matrix."""
    lens = CookeTriplet()
    positions = be.ravel(lens.surfaces.positions)

    whole = lens.paraxial.ray_transfer_matrix(1, 6)
    first = lens.paraxial.ray_transfer_matrix(1, 3)
    second = lens.paraxial.ray_transfer_matrix(4, 6)
    gap = float(be.to_numpy(positions[4] - positions[3]))
    transfer = be.array([[1.0, gap], [0.0, 1.0]])

    assert_allclose(be.matmul(second, be.matmul(transfer, first)), whole)


def test_ray_transfer_matrix_invalid_range(set_test_backend):
    """Out-of-bounds and inverted surface ranges are rejected."""
    lens = CookeTriplet()
    last = lens.surfaces.num_surfaces - 1

    with pytest.raises(ValueError, match="at least 1"):
        lens.paraxial.f2_range(0, 2)

    with pytest.raises(ValueError, match="largest valid index"):
        lens.paraxial.f2_range(1, last + 1)

    with pytest.raises(ValueError, match="must not exceed end"):
        lens.paraxial.ray_transfer_matrix(4, 2)


def test_f2_range_is_differentiable(set_test_backend):
    """The group EFL carries gradients back to the surface parameters."""
    if be.get_backend() != "torch":
        pytest.skip("Autodiff test only runs for torch backend")

    be.grad_mode.enable()
    radius_tensor = be.array(50.0)
    radius_tensor.requires_grad = True

    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=radius_tensor,
        thickness=5.0,
        material=IdealMaterial(n=1.5),
        is_stop=True,
    )
    lens.surfaces.add(index=2, radius=-50.0, thickness=95.0)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.5876, is_primary=True)

    lens.paraxial.f2_range(1, 2).backward()

    grad = lens.surfaces[1].geometry.radius.grad
    assert grad is not None
    assert be.to_numpy(grad) != 0


@pytest.mark.parametrize(
    "surface_type, coefficients",
    [("even_asphere", [0.01, 1e-5]), ("odd_asphere", [0.0, 0.01, 1e-5])],
)
def test_asphere_r2_term_adds_paraxial_power(
    set_test_backend, surface_type, coefficients
):
    """A flat asphere with an r^2 term C has paraxial curvature 2*C."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=be.inf,
        thickness=5.0,
        material=IdealMaterial(n=1.5),
        surface_type=surface_type,
        coefficients=coefficients,
    )
    lens.surfaces.add(index=2, radius=be.inf, thickness=100.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=2.0)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)

    # (n' - n) * 2 * C = 0.5 * 0.02 -> f = 100
    assert_allclose(lens.paraxial.f2(), 100.0)
    matrix = lens.paraxial.ray_transfer_matrix(1, 2)
    assert_allclose(matrix[1, 0], -0.01)
    # surface-by-surface trace: marginal ray at y = 1 leaves at u = -0.01
    lens.paraxial.trace(0, 1, 0.55)
    assert_allclose(lens.surfaces.u[-1], -0.01)


def _freeform_singlet(surface_type, epd=2.0, **shape):
    """A plano-convex lens (n = 1.5) with a freeform front surface."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        thickness=5.0,
        material=IdealMaterial(n=1.5),
        surface_type=surface_type,
        is_stop=True,
        **shape,
    )
    lens.surfaces.add(index=2, thickness=100.0)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=epd)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


_FLAT = {"radius": float("inf")}
_FLAT_TOROID = {"radius_x": float("inf"), "radius_y": float("inf")}
_ZERNIKE = {**_FLAT, "norm_radius": 10}


@pytest.mark.parametrize(
    "surface_type, shape",
    [
        ("toroidal", {**_FLAT_TOROID, "toroidal_coeffs_poly_y": [0.01, 1e-5]}),
        ("polynomial", {**_FLAT, "coefficients": [[0, 0, 0.01], [0, 0, 5], [7, 0, 0]]}),
        # T2(y / 10) = y^2 / 50 - 1, and T2(x / 10) = -1 at x = 0
        ("chebyshev", {**_FLAT, "coefficients": [[0, 0, 0.5]], "norm_x": 9, "norm_y": 10}),
        (
            "chebyshev",
            {
                **_FLAT,
                "coefficients": [[0, 0, 1.0], [0, 0, 3.0], [2.0, 0, 0.5]],
                "norm_x": 9,
                "norm_y": 10,
            },
        ),
        # T4 = 8 t^4 - 8 t^2 + 1
        (
            "chebyshev",
            {**_FLAT, "coefficients": [[0, 0, 0, 0, -0.125]], "norm_x": 9, "norm_y": 10},
        ),
        # Fringe: Z4 = 2 rho^2 - 1, Z5 = X^2 - Y^2, Z9 = 6 rho^4 - 6 rho^2 + 1
        ("zernike", {**_ZERNIKE, "zernike_type": "fringe", "coefficients": [0] * 3 + [0.5]}),
        ("zernike", {**_ZERNIKE, "zernike_type": "fringe", "coefficients": [0] * 4 + [-1]}),
        (
            "zernike",
            {**_ZERNIKE, "zernike_type": "fringe", "coefficients": [0] * 8 + [-1 / 6]},
        ),
        # Noll: Z4 = sqrt(3) (2 rho^2 - 1), Z6 = sqrt(6) (X^2 - Y^2)
        (
            "zernike",
            {
                **_ZERNIKE,
                "zernike_type": "noll",
                "coefficients": [0, 9, 9, 1 / 12**0.5, 9, 0],
            },
        ),
        (
            "zernike",
            {**_ZERNIKE, "zernike_type": "noll", "coefficients": [0] * 5 + [-(6**-0.5)]},
        ),
        # u^2 (1 - u^2) (a0 + a1 (13 - 16 u^2) / sqrt(19)) with u = r / 10
        ("forbes_qbfs", {**_FLAT, "radial_terms": {0: 1.0}, "norm_radius": 10}),
        (
            "forbes_qbfs",
            {**_FLAT, "radial_terms": {1: 19**0.5 / 13}, "norm_radius": 10},
        ),
        (
            "forbes_q2d",
            {**_FLAT, "freeform_coeffs": {("a", 0, 0): 1.0}, "norm_radius": 10},
        ),
    ],
)
def test_freeform_second_order_terms_add_paraxial_power(
    set_test_backend, surface_type, shape
):
    """Each surface is z = 0.01 y^2 near the vertex along x = 0, so with
    n = 1.5 the focal length is 1 / (0.5 * 2 * 0.01) = 100."""
    lens = _freeform_singlet(surface_type, **shape)
    assert_allclose(lens.paraxial.f2(), 100.0)
    lens.paraxial.trace(0, 1, 0.55)
    assert_allclose(lens.surfaces.u[-1], -0.01)


@pytest.mark.parametrize(
    "surface_type, shape",
    [
        (
            "toroidal",
            {"radius_x": 30, "radius_y": 50, "conic": -2, "toroidal_coeffs_poly_y": [1e-3]},
        ),
        ("polynomial", {"radius": 50, "coefficients": [[0, 0, 1e-3, 1e-4], [0] * 4]}),
        (
            "chebyshev",
            {
                "radius": 50,
                "coefficients": 0.02 * np.cos(np.arange(20.0)).reshape(4, 5),
                "norm_x": 10,
                "norm_y": 8,
            },
        ),
        (
            "zernike",
            {
                "radius": 50,
                "coefficients": 0.02 * np.cos(np.arange(20.0)),
                "norm_radius": 10,
                "zernike_type": "standard",
            },
        ),
        (
            "forbes_qbfs",
            {"radius": 50, "radial_terms": {0: 0.05, 2: 0.03}, "norm_radius": 10},
        ),
        (
            "forbes_q2d",
            {
                "radius": 50,
                "conic": -0.5,
                "freeform_coeffs": {
                    ("a", 0, 0): 0.05,
                    ("a", 0, 1): -0.02,
                    ("a", 2, 0): 0.04,
                    ("a", 2, 1): 0.03,
                    ("b", 2, 0): 0.05,
                    ("a", 3, 0): 0.02,
                },
                "norm_radius": 10,
            },
        ),
    ],
)
def test_paraxial_radius_is_the_curvature_of_the_sag(
    set_test_backend, surface_type, shape
):
    """1 / R is d2z/dy2 at the vertex, for mixed terms on a curved base and
    after the surface is scaled and flipped."""
    geometry = _freeform_singlet(surface_type, **shape).surfaces[1].geometry
    for change in (lambda: None, lambda: geometry.scale(2.0), geometry.flip):
        change()
        h = 1e-2
        x = be.array([0.0, 0.0, 0.0])
        z = be.to_numpy(geometry.sag(x, be.array([-h, 0.0, h])))
        curvature = (z[0] - 2 * z[1] + z[2]) / h**2
        assert abs(curvature - 0.5 * float(geometry.radius) ** -1) > 1e-4
        assert_allclose(1 / geometry.paraxial_radius, curvature, atol=1e-6)


@pytest.mark.parametrize(
    "surface_type, shape",
    [
        ("toroidal", {"radius_x": 30, "radius_y": 50, "toroidal_coeffs_poly_y": [0, 1e-5]}),
        ("polynomial", {"radius": 50}),
        ("polynomial", {"radius": 50, "coefficients": [[0, 0.1], [0.1, 0.1]]}),
        ("polynomial", {"radius": 50, "coefficients": [[0, 0, 0], [0, 0, 1], [1, 0, 0]]}),
        ("chebyshev", {"radius": 50, "norm_x": 9, "norm_y": 9}),
        (
            "chebyshev",
            {"radius": 50, "coefficients": [[0, 0.1, 0, 0.1]], "norm_x": 9, "norm_y": 9},
        ),
        ("zernike", {"radius": 50, "norm_radius": 10}),
        # Fringe Z6 = 2 X Y, Z7 and Z8 = (3 rho^2 - 2) rho cos(phi) and sin(phi)
        (
            "zernike",
            {
                "radius": 50,
                "coefficients": [1, 1, 1, 0, 0, 1, 1, 1],
                "norm_radius": 10,
                "zernike_type": "fringe",
            },
        ),
        ("forbes_qbfs", {"radius": 50, "norm_radius": 10}),
        (
            "forbes_q2d",
            {"radius": 50, "freeform_coeffs": {("b", 2, 0): 0.1}, "norm_radius": 10},
        ),
    ],
)
def test_freeform_without_second_order_y_term_keeps_base_radius(
    set_test_backend, surface_type, shape
):
    """Terms that do not curve the y-z profile leave the focal length alone."""
    lens = _freeform_singlet(surface_type, **shape)
    assert_allclose(lens.paraxial.f2(), 100.0)


@pytest.mark.parametrize("coefficients", [[], [0.0, 1e-5]])
def test_asphere_without_r2_term_keeps_base_radius(set_test_backend, coefficients):
    """Without an r^2 term the paraxial radius is the base radius."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.geometries.even_asphere import EvenAsphere

    geometry = EvenAsphere(CoordinateSystem(), radius=50.0, coefficients=coefficients)
    assert_allclose(geometry.paraxial_radius, 50.0)


@pytest.mark.parametrize(
    "lens_cls", [CementedAchromat, TelescopeDoublet, CookeTriplet, Telephoto]
)
@pytest.mark.parametrize(
    "field_type", ["angle", "paraxial_image_height", "real_image_height"]
)
def test_trace_at_infinity_matches_marginal_and_chief_ray(
    set_test_backend, lens_cls, field_type
):
    """trace() from an object at infinity gives the marginal and the chief ray
    at every surface, also when the entrance pupil is at the first surface
    (CementedAchromat, TelescopeDoublet: stop on surface 1), where the start
    slope was 0/0 (#1082). A ray through the edge of both is their sum."""
    lens = lens_cls()
    if field_type != "angle":
        lens.fields.set_type(field_type)
    wl = lens.primary_wavelength
    ya, ua = lens.paraxial.marginal_ray()
    yc, uc = lens.paraxial.chief_ray()
    for Hy, Py, y_ref, u_ref in (
        (0, 1, ya, ua),
        (1, 0, yc, uc),
        (1, 1, ya + yc, ua + uc),
    ):
        lens.paraxial.trace(Hy, Py, wl)
        y = lens.surfaces.y
        u = lens.surfaces.u
        assert be.all(be.isfinite(y)) and be.all(be.isfinite(u))
        assert_allclose(y[1:], y_ref[1:], atol=1e-9)
        assert_allclose(u[1:], u_ref[1:], atol=1e-9)


@pytest.mark.parametrize("Hy, Py", [(0, 1), (1, 0), (1, 1), (-0.5, 0.3)])
def test_trace_of_angle_field_starts_at_finite_object(set_test_backend, Hy, Py):
    """A thin lens with f = 50 images an object 100 in front of it with
    magnification -1. The stop 20 behind it has its image, the entrance pupil,
    at 1 / (1/20 - 1/50) = 100/3 behind the lens, so 400/3 from the object."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100)
    lens.surfaces.add(index=1, surface_type="paraxial", f=50, thickness=20)
    lens.surfaces.add(index=2, thickness=80, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(value=0.55, is_primary=True)

    lens.paraxial.trace(Hy, Py, 0.55)

    chief = math.tan(math.radians(5 * Hy))  # slope of the chief ray
    marginal = 5 * Py / (400 / 3)  # slope of the marginal ray
    y_object = -400 / 3 * chief
    y_lens = -100 / 3 * chief + 100 * marginal
    y_stop = 80 * marginal
    assert_allclose(
        lens.surfaces.y[:, 0], [y_object, y_lens, y_stop, -y_object], atol=1e-12
    )


def test_paraxial_start_at_infinity_avoids_the_entrance_pupil(set_test_backend):
    """The start plane is 10 in front of both the first surface and the
    entrance pupil, so it is never the entrance pupil, wherever that lies."""
    from optiland.fields.field_types.base import BaseFieldDefinition

    lens = CementedAchromat()
    z1 = lens.surfaces.positions[1]
    for EPL in (-25.0, -10.0, 0.0, 7.5):
        y0, z0 = BaseFieldDefinition._paraxial_start_at_infinity(
            lens, 0.1, be.array([2.0]), be.array(EPL)
        )
        z_ep = z1 + EPL
        assert_allclose(z0, min(z1, z_ep) - 10.0)
        # the ray reaches height 2 in the entrance pupil with slope 0.1
        assert_allclose(y0 + 0.1 * (z_ep - z0), 2.0)


def _singlet_with_fields(field_type: str, *fields: tuple[float, float]) -> Optic:
    """A singlet with its stop on the back surface, an axial field and others."""
    distance = 200.0 if field_type == "object_height" else be.inf
    lens = Optic()
    lens.surfaces.add(index=0, thickness=distance)
    lens.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    lens.surfaces.add(index=2, radius=-50.0, thickness=45.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type(field_type)
    for x, y in ((0.0, 0.0), *fields):
        lens.fields.add(x=x, y=y)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize(
    "field_type",
    ["angle", "object_height", "paraxial_image_height", "real_image_height"],
)
@pytest.mark.parametrize(
    "fields",
    [
        [(0.0, -5.0)],
        [(5.0, 0.0)],
        [(3.0, -4.0)],
        [(0.0, 3.0), (0.0, -5.0)],
    ],
)
def test_chief_ray_depends_on_the_size_of_the_field_only(
    set_test_backend, field_type, fields
):
    """The chief ray is the ray of Hy = +1, whichever way the fields point."""
    lens = _singlet_with_fields(field_type, *fields)
    reference = _singlet_with_fields(field_type, (0.0, 5.0))

    for value, expected in zip(
        lens.paraxial.chief_ray(), reference.paraxial.chief_ray(), strict=True
    ):
        assert float(be.max(be.abs(expected))) > 0.0
        assert_allclose(value, expected)
    y_chief, _ = lens.paraxial.chief_ray()
    lens.paraxial.trace(1, 0, lens.primary_wavelength)
    assert_allclose(lens.surfaces.y[1:], y_chief[1:], atol=1e-9)

    # A centered lens: the same Seidel sums and semi-apertures too.
    assert_allclose(lens.aberrations.seidels(), reference.aberrations.seidels())
    for optic in (lens, reference):
        optic.updater.update_paraxial()
    for surface, expected in zip(lens.surfaces, reference.surfaces, strict=True):
        assert_allclose(surface.semi_aperture, expected.semi_aperture)


@pytest.mark.parametrize(
    ("object_distance", "image_thickness", "expected_mag"),
    [
        (100.0, -100.0, -1.0),
        (150.0, -75.0, -0.5),
        (75.0, -150.0, -2.0),
    ],
)
def test_magnification_single_concave_mirror(
    set_test_backend, object_distance, image_thickness, expected_mag
):
    """Single-mirror magnification has the same sign as the real-ray image."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=object_distance)
    lens.surfaces.add(
        index=1,
        radius=-100.0,
        thickness=image_thickness,
        material="mirror",
        is_stop=True,
    )
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 1.0)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.fields.add(y=1e-3)
    lens.wavelengths.add(0.55, is_primary=True)

    assert_allclose(lens.paraxial.magnification(), expected_mag, atol=1e-12)
    rays = lens.trace_generic(Hx=0, Hy=1, Px=0, Py=0, wavelength=0.55)
    assert_allclose(rays.y / 1e-3, expected_mag, atol=1e-9)


@pytest.mark.parametrize("extra_flat_mirrors", [0, 1, 2])
def test_magnification_parity_for_odd_and_even_mirror_counts(
    set_test_backend, extra_flat_mirrors
):
    """Adding flat fold mirrors preserves the transverse magnification sign."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100.0)
    lens.surfaces.add(
        index=1,
        radius=-100.0,
        thickness=-100.0 if extra_flat_mirrors == 0 else -50.0,
        material="mirror",
        is_stop=True,
    )
    if extra_flat_mirrors == 1:
        lens.surfaces.add(index=2, radius=be.inf, thickness=50.0, material="mirror")
        lens.surfaces.add(index=3)
    elif extra_flat_mirrors == 2:
        lens.surfaces.add(index=2, radius=be.inf, thickness=25.0, material="mirror")
        lens.surfaces.add(index=3, radius=be.inf, thickness=-25.0, material="mirror")
        lens.surfaces.add(index=4)
    else:
        lens.surfaces.add(index=2)

    lens.set_aperture("EPD", 1.0)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.fields.add(y=1e-3)
    lens.wavelengths.add(0.55, is_primary=True)

    assert_allclose(lens.paraxial.magnification(), -1.0, atol=1e-12)
    rays = lens.trace_generic(Hx=0, Hy=1, Px=0, Py=0, wavelength=0.55)
    assert_allclose(rays.y / 1e-3, -1.0, atol=1e-9)
