# see https://confluence.slac.stanford.edu/spaces/SCIGRPS/pages/192191503/FSSC+Pass+8+Energy+Dispersion
# OR https://fermi.gsfc.nasa.gov/ssc/data/analysis/documentation/Cicerone/Cicerone_LAT_IRFs/IRF_E_dispersion.html
# for definition of parameters and functional forms

from astropy.io import fits
import numpy as np
from scipy.special import gamma

from . import pycaldb
from importlib import reload
reload(pycaldb)

def edisp_base(x,S,K,B,P):
    fac = P/(S*gamma(1./P))*K/(1+K**2)
    x = x - B
    v1 = np.exp(-(np.abs(x)*K/S)**P)
    v2 = np.exp(-(np.abs(x)/(S*K))**P)
    rvals = np.where(x>=0,v1,v2)
    return fac*rvals

class EDISPScaleFunc():
    """ Functor implementing the PSF energy pre-scaling."""

    def __init__(self,edisp_scaling_params):
        self._p = edisp_scaling_params

    def __call__(self,e,c):
        # scaling is in "logE" and cos(theta).  Presumably logE is
        # log10(E/1MeV).
        # (Yes, I verified this definition of LogE in Edisp3.cxx in the
        # FermiTools/irfs repository.)
        e = np.log10(e)
        c0,c1,c2,c3,c4,c5 = self._p
        return c0*e**2 + \
               c1*c**2 + \
               c2*e    + \
               c3*c    + \
               c4*e*c  + \
               c5

class CALDBEdisp(object):

    def __init__(self,irf='P8R3_SOURCE_V3'):
        self._readCALDB(irf)

    def _readCALDB(self,irf):

        man = pycaldb.CALDBManager(irf)

        def tab(dat):
            psfp = ['F','S1','K1','BIAS','BIAS2','S2','K2','PINDEX1','PINDEX2']
            ne = dat['energ_lo'].shape[-1]
            nc = dat['ctheta_lo'].shape[-1]
            tabs = np.asarray(
                    [np.reshape(dat[p],[nc,ne]).transpose() for p in psfp])
            ebounds = np.squeeze(dat['energ_lo']),np.squeeze(dat['energ_hi'])
            cbounds = np.squeeze(dat['ctheta_lo']),np.squeeze(dat['ctheta_hi'])
            return ebounds,cbounds,tabs

        hdus = [fits.open(x) for x in man.get_edisp()]
        self._scale_funcs = dict()
        self._edisp_params = dict()
        self._ebounds = dict()
        self._cbounds = dict()
        for hdu in hdus:
            for table in hdu:
                if table.name.startswith('EDISP_SCALING'):
                    event_type = table.name.split('_')[-1]
                    val = np.squeeze(table.data.field('EDISPSCALE'))
                    sf = np.squeeze(val)
                    self._scale_funcs[event_type] = EDISPScaleFunc(sf)
                elif table.name.startswith('ENERGY DISPERSION'):
                    event_type = table.name.split('_')[-1]
                    dat = table.data
                    ebounds,cbounds,edisp_params = tab(dat)
                    self._ebounds[event_type] = ebounds
                    self._cbounds[event_type] = cbounds
                    # table shape is nparam(9) x nenergy x ncostheta
                    # Parameters are F,S1,... see "tab" above
                    self._edisp_params[event_type] = edisp_params
            hdu.close()

    def ecens(self,event_type):
        elo,ehi = self._ebounds[event_type]
        return (elo*ehi)**0.5

    def ccens(self,event_type):
        clo,chi = self._cbounds[event_type]
        return 0.5*(clo+chi)

    def event_types(self):
        return self._psf_params.keys()

    def get_p(self,e,event_type):
        elo,ehi = self._ebounds[event_type]
        idx = min(np.searchsorted(ehi,e),len(ehi) - 1)
        return self._edisp_params[event_type][:,idx,:]

    def __call__(self, e, event_type, deltaE):
        """ Return the energy dispersion density at given energy and 
            relative energy offset.

        Parameters
        ----------
        e : energy (true energy, MeV, should be a scalar)
        event_type : e.g. FRONT, BACK, PSF0, ..., PSF3
        deltaE : relative offset, (e'-e)/e, with e' the observed energy,
            may be an array

        Returns
        -------
        The EDISP density in each cosine theta bin.
        """
        e = np.asarray(e)
        # scale for each cos(theta) bin
        scale = self._scale_funcs[event_type](e,self.ccens(event_type))
        x = np.outer(deltaE,1./scale) # ndelta x ncostheta
        # parameters for each cos(theta) bin
        F,S1,K1,B1,B2,S2,K2,P1,P2 = self.get_p(e,event_type)
        y1 = edisp_base(x,S1,K1,B1,P1)
        y2 = edisp_base(x,S2,K2,B2,P2)
        return F*y1 + (1-F)*y2

    def get_weights(self, e, event_type, deltaE):
        """ Return weights suitable for a convolution matrix.  In this
            case, the delta array provided should give the energies of
            neighboring bins.  Normalization is applied so that no
            photons will be "lost".
        """
        wts = self(e,event_type,deltaE)
        return wts * (1./wts.sum(axis=0))

