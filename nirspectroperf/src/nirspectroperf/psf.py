"""
This module is for modeling the PSF of the spectrograph. The main goal is to
do so quickly enough to be part of the inner inference loop.

Note that one needs to set STPSF_PATH envar before using anything that 
depends on stpsf
"""

__all__ = ['NIRSpecPSF']

import time
from abc import ABC, abstractmethod

import numpy as np

from astropy import units as u
from astropy.time import Time

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

class PSFBase(ABC):
    def __init__(self, oversampling=1, fov=None):
        self._oversampling = oversampling

        self._fov_pixels = self._fov_arcsec = None
        if u.arcsec.is_equivalent(fov):
            self._fov_arcsec = fov.to_value(u.arcsec)
        elif u.pixel.is_equivalent(fov):
            self._fov_pixels = fov.to_value(u.pixel)
        else:
            self._fov_pixels = fov

    @abstractmethod
    def evaluate_psf(self, xslit, yslit, wavelength):
        """
        should return psf_x, psf_y, psf_flux where psf_x/y are in native pixel coordinates.

        All three arrays use the (x, y) indexing convention: axis 0 is x and
        axis 1 is y, i.e. ``psf_x`` varies along axis 0 and ``psf_y`` along axis 1.
        """
        pass

    @staticmethod
    def _xyoffconv(xoff, yoff):
        """
        if un-united, assuming arcseconds as a fast path
        """
        x0asec = xoff
        if hasattr(xoff, 'unit'):
            if xoff.unit.is_equivalent(u.dimensionless_unscaled):
                x0asec = NIRSpecPSF.msa_slit_width.to_value(u.arcsec) * xoff
            elif xoff.unit.is_equivalent(u.pixel):
                raise ValueError('"pixel" is ambiguous for offsets - use dimensionless_unscaled for fraction of slit')
            else:
                x0asec = xoff.to_value(u.arcsec)

        y0asec = yoff
        if hasattr(yoff, 'unit'):
            if yoff.unit.is_equivalent(u.dimensionless_unscaled):
                y0asec = NIRSpecPSF.msa_slit_width.to_value(u.arcsec) * yoff
            elif yoff.unit.is_equivalent(u.pixel):
                raise ValueError('"pixel" is ambiguous for offsets - use dimensionless_unscaled for fraction of slit')
            else:
                y0asec = yoff.to_value(u.arcsec)


        return x0asec, y0asec

    @property
    def oversampling(self):
        return self._oversampling

    @property
    def fov_pixels(self):
        return self._fov_pixels

    @property
    def fov_arcsec(self):
        return self._fov_arcsec

    @property
    def fov(self):
        if self._fov_pixels is not None:
            return self._fov_pixels << u.pixel
        
        return self._fov_arcsec << u.arcsec


class NIRSpecPSF(PSFBase):
    msa_slit_width = 0.2 * u.arcsec
    msa_slit_height = 0.46 * u.arcsec

    def __init__(self, 
                    observation_template_dm, 
                    slit, 
                    oversampling=4, 
                    fov=48):
        #TODO: replace with lazy loading in py 3.15?
        import stpsf  # here due to this doing things at import time

        super().__init__(oversampling=oversampling, fov=fov)
        
        self.nirspec_psf = nrs = stpsf.NIRSpec()
        # at the time of this writing, the detector position variance is probably not right, or at leat not important
        #nrs.detector = observation_template_dm.meta.instrument.detector
        nrs.filter = observation_template_dm.meta.instrument.filter
        nrs.disperser = observation_template_dm.meta.instrument.grating
        xdet, ydet = slit.meta.wcs.transform('detector', 'sca', *np.indices(slit.data.shape)[::-1])
        nrs.detector_position = (np.mean(xdet), np.mean(ydet))
        nrs.load_wss_opd_by_date(Time(observation_template_dm.meta.exposure.mid_time, format='mjd'))

        nrs.image_mask = 'Single MSA open shutter'

        self.last_header = None

    def evaluate_psf(self, xslitoff, yslitoff, wavelength, whichext='OVERDIST'):
        """
        xslit/yslit can be quantity or fraction of slit width/height, 0 is 
        centered in the slit
        wavelength must be a quantity

        returns a (psf_x, psf_y, psf_flux) where psf_x/y are in detector pixel
        coordinates relative to the source position in the slit (i.e., (0, 0) 
        is the center of the source).  All arrays are indexed [x, y].

        If `whichext` is None, return the whole fits file instead
        """
        nrs = self.nirspec_psf

        
        x0asec, y0asec = self._xyoffconv(xslitoff, yslitoff)

        nrs.options.update({'source_offset_x': x0asec, 'source_offset_y': y0asec})
        psffits = nrs.calc_psf(monochromatic=wavelength.to_value(u.meter), 
                               oversample=self.oversampling, 
                               fov_arcsec=self.fov_arcsec,
                               fov_pixels=self.fov_pixels,
                               display=False)
        
        # FITS data are [y, x]; transpose to the package-wide [x, y] convention
        if whichext is None:
            self.last_header = psffits[0].header
            return psffits
        else:
            psf_flux = psffits[whichext].data.T
            self.last_header = psffits[whichext].header

            xs, ys = np.indices(psf_flux.shape)
            psf_x = (xs - (xs.shape[0]-1)/2 - x0asec/self.last_header['PIXELSCL'])/self.last_header['OVERSAMP']
            psf_y = (ys - (ys.shape[1]-1)/2 - y0asec/self.last_header['PIXELSCL'])/self.last_header['OVERSAMP']

            return psf_x, psf_y, psf_flux

    @property
    def detector_pixelscale(self):
        # the header comment for PIXELSCL says "Scale in arcsec/pix (after oversampling)"
        return (1/(self.last_header['PIXELSCL']*self.last_header['OVERSAMP'])) << (u.pixel/u.arcsec)

    @property
    def oversampled_pixelscale(self):
        # the header comment for PIXELSCL says "Scale in arcsec/pix (after oversampling)"
        return (1/self.last_header['PIXELSCL']) << (u.pixel/u.arcsec)

    def make_psf_points(self, n, wavelength, whichext='OVERDIST', slit_fraction=1, pbar=True):
        psfxoffs = (np.random.rand(n)-0.5)*self.msa_slit_width*slit_fraction
        psfyoffs = (np.random.rand(n)-0.5)*self.msa_slit_height*slit_fraction

        if pbar:
            if pbar is True:
                from tqdm.auto import tqdm as pbar
        else:
            pbar = lambda x: x

        psfress = [self.evaluate_psf(x, y, wavelength, whichext)
                for x, y in pbar(list(zip(psfxoffs, psfyoffs)))]
        
        psfs = [p[2] for p in psfress]
        xpxs = [p[0] for p in psfress]
        ypxs = [p[1] for p in psfress]
        
        return np.array(psfs), np.array(xpxs), np.array(ypxs), np.array(psfxoffs), np.array(psfyoffs)

    def make_psf_grid(self, n, wavelength, whichext='OVERDIST', slit_fraction=1, pbar=True):
        nperax = int(n**0.5)
        if nperax != n**0.5:
            raise ValueError("n must be a perfect square")

        halfw = 0.5*self.msa_slit_width
        psfxs = np.linspace(-halfw * slit_fraction, halfw * slit_fraction, nperax)
        halfh = 0.5*self.msa_slit_height
        psfys = np.linspace(-halfh * slit_fraction, halfh * slit_fraction, nperax)

        if pbar:
            if pbar is True:
                from tqdm.auto import tqdm as pbar
        else:
            pbar = lambda x: x

        psfress = []
        xs = []
        ys = []
        t = pbar(total=n)
        for x in psfxs:
            for y in psfys:
                psfress.append(self.evaluate_psf(x, y, wavelength, whichext))
                xs.append(x)
                ys.append(y)
                t.update()

        psfs = [p[2] for p in psfress]
        xpxs = [p[0] for p in psfress]
        ypxs = [p[1] for p in psfress]

        return np.array(psfs), np.array(xpxs), np.array(ypxs), np.array(xs), np.array(ys)


class GaborLayer(eqx.Module):
    w0: float
    s0: float
    lin1: eqx.nn.Linear
    #lin2: eqx.nn.Linear
    
    def __init__(self, nin, nout, w0=20, s0=10, rkey=None,trainable0s=True):
        if rkey is None:
            rkey = jax.random.PRNGKey(0)

        rk1, = jax.random.split(rkey, 1)
        self.lin1 = eqx.nn.Linear(nin, nout, key=rk1)

        if trainable0s:
            self.w0 = jnp.array(w0, dtype=jnp.float32)
            self.s0 = jnp.array(s0, dtype=jnp.float32)
        else:
            self.w0 = w0
            self.s0 = s0

    def __call__(self, x):
        x1 = self.lin1(x)

        return self.nonlinearity(x1)
    
class CosGaborLayer(GaborLayer):
    def nonlinearity(self, x1):
        return jnp.cos(self.w0 * x1) * jnp.exp(-(x1 * self.s0)**2)

class ComplexGaborLayer(GaborLayer):
    def nonlinearity(self, x1):
        t1 = x1 * (self.w0 * 1j)

        z = x1 * self.s0

        # these seem like they should be the same but the last one seems to handle corner cases better
        #t2 = jnp.abs(z)**2
        #t2 = z * z.conj()
        t2 = jnp.real(z)**2 + jnp.imag(z)**2

        return jnp.exp(t1-t2)


class PSFWIRE(eqx.Module):
    layers: list
    outscale: float
    outmin: float

    def __init__(self, n_in_coo,
                       hidden_size=256, 
                       num_hidden_layers=2, 
                       final_activation=jax.nn.sigmoid,
                       rkey=None,
                       complex=True,
                       w0=20, s0=10,
                       outscale=1.0, outmin = 0,
                       trainable_activations=False):
        if rkey is None:
            rkey = jax.random.PRNGKey(0)

        rkeys = jax.random.split(rkey, num_hidden_layers+2)

        if complex:
            layers = [ComplexGaborLayer(n_in_coo, hidden_size, rkey=rkeys[0],
                                    w0=w0, s0=s0, trainable0s=trainable_activations)]
            for i in range(num_hidden_layers):
                layers.append(ComplexGaborLayer(hidden_size, hidden_size, rkey=rkeys[i+1],
                                            w0=w0, s0=s0, trainable0s=trainable_activations))

            layers.append(eqx.nn.Linear(hidden_size, 1, key=rkeys[-1]))
            layers.append(jnp.real)
        else:
            layers = [CosGaborLayer(n_in_coo, hidden_size, rkey=rkeys[0],
                                    w0=w0, s0=s0, trainable0s=trainable_activations)]
            for i in range(num_hidden_layers):
                layers.append(CosGaborLayer(hidden_size, hidden_size, rkey=rkeys[i+1],
                                            w0=w0, s0=s0, trainable0s=trainable_activations))

            layers.append(eqx.nn.Linear(hidden_size, 1, key=rkeys[-1]))
        layers.append(final_activation)

        self.layers = layers
        self.outscale = outscale
        self.outmin = outmin

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        x = x * self.outscale + self.outmin
        return x.squeeze()

class CoordinateNormalizer:
    def __init__(self, coord):
        if coord is None:
            self.min = None
            self.ptp = None
        else:
            self.min = jnp.min(coord, axis=-1)
            self.ptp = jnp.ptp(coord, axis=-1)

    def normalize(self, coord):
        return ((coord.T - self.min)/self.ptp).T * 2 - 1
    
    def denormalize(self, norm_coord):
        return ((norm_coord.T + 1)/2 * self.ptp + self.min).T

    def split(self, idxs1, idxs2):
        min1 = self.min[np.array(idxs1)]
        min2 = self.min[np.array(idxs2)]
        ptp1 = self.ptp[np.array(idxs1)]
        ptp2 = self.ptp[np.array(idxs2)]

        n1 = CoordinateNormalizer(None)
        n1.min = min1
        n1.ptp = ptp1

        n2 = CoordinateNormalizer(None)
        n2.min = min2
        n2.ptp = ptp2

        return n1, n2


class NIRSpecPSFINREmulator(PSFBase):
    """
    PSF emulator.  ``xygrid`` and the evaluated PSF arrays are indexed [x, y]
    (axis 0 is x, axis 1 is y), matching `NIRSpecPSF.evaluate_psf`.
    """
    def __init__(self, trained_model, coordinate_normalizer, xygrid, 
                 normalize_flux=True, oversampling=4, fov=48, 
                 oversampled_pixelscale=None):
        super().__init__(oversampling=oversampling, fov=fov)
        if isinstance(oversampled_pixelscale, u.Quantity): 
            if oversampled_pixelscale.unit.is_equivalent(u.arcsec/u.pixel):
                self.oversampled_pixelscale = (1/oversampled_pixelscale).to(u.pixel/u.arcsec)
            else:
                self.oversampled_pixelscale = oversampled_pixelscale.to(u.pixel/u.arcsec)
        else:
            raise ValueError('oversampled_pixelscale must be an astropy Quantity')

        self.trained_model = trained_model

        self._xgrid, self._ygrid = self._xygrid = xygrid

        npx, noff = coordinate_normalizer.split([0, 1], [2, 3])
        self.coordinate_normalizer = npx
        self.offset_normalizer = noff

        if len(coordinate_normalizer.min) == 5:
            _, nwave = coordinate_normalizer.split([0, 1, 2 ,3], [4,])
            self.wavelength_normalizer = nwave

        self._vmapped_trained_model = jax.vmap(self.trained_model)

        # here we pre-prepare an input array.  The first two elements of the first dimension are
        # pre-populated with the pixel coordinates since those don't change. The latter two 
        # elements are populated at evaluation time
        uxygrid = jnp.array(self.coordinate_normalizer.normalize(np.array(self._xygrid)))
        self._ingrid = jnp.concatenate([uxygrid, jnp.zeros((2, *uxygrid.shape[1:]))], axis=0)

        self.normalize_flux = normalize_flux

        self._jitted_eval = None

    @property
    def xygrid(self):
        return self._xygrid

    @property
    def fast_dpxpxas(self):
        if not hasattr(self, '_dpxpxas'):
            self._dpxpxas = self.detector_pixelscale.to_value(u.pixel/u.arcsec)
        return self._dpxpxas

    def evaluate_psf(self, xslitoff, yslitoff, wavelength):
        if self._jitted_eval is None:
            self._jitted_eval = jax.jit(self._do_eval)

        x0asec, y0asec = self._xyoffconv(xslitoff, yslitoff)
        dpxscale = self.fast_dpxpxas
        xg = self._xgrid - x0asec*dpxscale
        yg = self._ygrid - y0asec*dpxscale

        psf = self._jitted_eval(xslitoff, yslitoff, wavelength)

        return xg, yg, psf

    def _do_eval(self, xslitoff, yslitoff, wavelength):
        # we currently ignore wavelength since the variation is basically nil

        xyoffs = jnp.array([xslitoff, yslitoff])
        uxo, uyo = self.offset_normalizer.normalize(xyoffs)

        inarr = self._ingrid
        inarr = inarr.at[2].set(uxo)
        inarr = inarr.at[3].set(uyo)

        psf = self._vmapped_trained_model(inarr.reshape(4, -1).T).reshape(inarr.shape[1:])

        if self.normalize_flux:
            psf = psf / psf.sum()
            if self.normalize_flux is not True:
                psf *= self.normalize_flux

        return psf
        
    @classmethod
    def train(cls, psfarrs, psfxoffs, psfyoffs, batch_size, nepochs, 
              ncycles, minlr, peaklr, warmup_fraction,
              rkey,
              xypx=None,
              loss_meantologweight='progressive', loss_eps=0,
              pbar=True, oversampling=4, fov=48, 
              oversampled_pixelscale=None,
              **inrkwargs):
        """
        ``psfarrs`` has shape (npsf, nx, ny), i.e. each PSF is indexed [x, y]
        (as returned by `NIRSpecPSF.make_psf_grid`/`make_psf_points`).

        If xypx is given, it should be for the *0 offset* PSF, also indexed
        [x, y].  Otherwise (i.e. if None), it will be generated assuming the PSF
        at 0 offset is centered at the middle of the pixel grid.
        """
        if 'n_in_coo' in inrkwargs and inrkwargs['n_in_coo'] != 4:
            raise ValueError("n_in_coo should not be specified in inrkwargs")
        inrkwargs['n_in_coo'] = 4

        inrkwargs.setdefault('hidden_size', 128)
        inrkwargs.setdefault('num_hidden_layers', 2)
        inrkwargs.setdefault('s0', 10)
        inrkwargs.setdefault('w0', 20)
        
        model = PSFWIRE(**inrkwargs)

        psfarrspall = psfarrs.reshape(psfarrs.shape[0], -1)

        if xypx is None:
            xpx, ypx = jnp.indices(psfarrs.shape[1:])
            xpx = (xpx - (xpx.shape[0]-1)/2) / oversampling
            ypx = (ypx - (ypx.shape[1]-1)/2) / oversampling
        else:
            xpx, ypx = xypx

        xpxall = jnp.broadcast_to(xpx.ravel(), psfarrspall.shape)
        ypxall = jnp.broadcast_to(ypx.ravel(), psfarrspall.shape)

        psfxall = jnp.broadcast_to(psfxoffs[..., None], psfarrspall.shape)
        psfyall = jnp.broadcast_to(psfyoffs[..., None], psfarrspall.shape)

        xs = jnp.stack((xpxall.ravel(), ypxall.ravel(), psfxall.ravel(), psfyall.ravel()), axis=-1).astype(float)
        xnorm = CoordinateNormalizer(xs.T)
        
        xs = xnorm.normalize(xs.T).T
        ys = jnp.array(psfarrspall.ravel()/psfarrspall.max())

        def mloss(model, x, y, wl=0.5, eps=0):
            yp = jax.vmap(model)(x)
            yt = y

            lterm = jnp.log((yp/(yt + eps) + yt/(yp + eps))/2)/17.7
            mseterm = (yt-yp)**2
            losses = wl * lterm + (1 - wl) * mseterm

            return np.mean(losses)

        @eqx.filter_jit
        def make_step(model, opt_state, x, y, opt_updater, wl, eps):
            loss, grads = eqx.filter_value_and_grad(mloss)(model, x, y, wl=wl, eps=eps)
            updates, opt_state = opt_updater(grads, opt_state)
            model = eqx.apply_updates(model, updates)
            return model, opt_state, loss

        ntot = nepochs
        single_schedule = optax.schedules.warmup_cosine_decay_schedule(
                init_value=minlr,
                peak_value=peaklr,
                warmup_steps=int(ntot*warmup_fraction/ncycles),
                decay_steps=int(ntot/ncycles),
                end_value=minlr
            )
        lr_schedule = optax.schedules.join_schedules([single_schedule]*ncycles, ((np.arange(ncycles-1)+1)*ntot/ncycles).astype(int))
        optimizer = optax.inject_hyperparams(optax.adam)(learning_rate=lr_schedule)

        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        losses = jnp.ones((nepochs,)) * jnp.nan
        if pbar:
            if pbar is True:
                from tqdm.auto import tqdm
                pbar = tqdm
            else:
                f = None
                try: 
                    f = float(pbar)
                except:
                    pass # assume it failed and continue
                if f is not None:
                    pbar = lambda x: PrintFracPbar(x, printfrac=f)
        else:
            pbar = lambda x:x

        pb = pbar(range(nepochs))
        lrs = []
        for i in pb:
            rkey, subkey = jax.random.split(rkey)
            batch_idx = jax.random.choice(subkey, ys.size, shape=(batch_size,), replace=False)#, p=sampleprobs)
            xi = xs[batch_idx]
            yi = ys[batch_idx]
            if loss_meantologweight == 'progressive':
                fraccycle = (i / (nepochs-1) * ncycles )% 1
                wls = (np.ones(batch_size)*(1-fraccycle)) 
                model, opt_state, loss_value = make_step(model, opt_state, xi, yi, optimizer.update, 
                                                        wl=wls, eps=loss_eps)
            else:
                model, opt_state, loss_value = make_step(model, opt_state, xi, yi, optimizer.update, 
                                                        wl=loss_meantologweight, eps=loss_eps)

            losses = losses.at[i].set(loss_value)
            lrs.append(opt_state.hyperparams['learning_rate'])
            if hasattr(pb, 'set_postfix'):
                pb.set_postfix({"loss": losses[i]})

        newobj = cls(model, xnorm, (xpx, ypx), oversampling=oversampling, fov=fov, oversampled_pixelscale=oversampled_pixelscale)
        newobj.training_parameters = {}
        for pnm in ['nepochs', 'batch_size', 'loss_meantologweight', 'loss_eps', 'ncycles', 'ntot', 'minlr', 'peaklr', 'warmup_fraction', 'rkey', 'xypx', 'oversampling', 'fov']:
            newobj.training_parameters[pnm] = locals()[pnm]

        train_info = {
            'losses': losses,
            'learning_rates': lrs
        }
        return newobj, train_info
    
    @property
    def detector_pixelscale(self):
        if self.oversampled_pixelscale is None:
            return None
        else:
            return self.oversampled_pixelscale / self.oversampling

class PrintFracPbar:
    def __init__(self, wrapped, printfrac=.1, total=None):
        self.wrapped = wrapped
        self.printfrac = printfrac

        self.current = None
        self.lenwrapped = total
        self.starttime = None

    def __iter__(self):
        if self.current is None:
            lenwrapped = len(self.wrapped)
            new = self.__class__(iter(self.wrapped), self.printfrac, total=lenwrapped)
            new.current = 0
            return new
        else:
            return self

    def __next__(self):
        if self.starttime is None:
            self.starttime = time.time()
            
        nextelem = next(self.wrapped) #raises stop when done
        et = time.time()

        if self.current % int(self.lenwrapped * self.printfrac) == 0:
            if self.current != 0:
                dt = et - self.starttime
                currfrac = self.current / self.lenwrapped
                remaining_time = (dt/currfrac) * (1-currfrac)
                print(f'On iter {self.current} of {self.lenwrapped} ({currfrac:.3%}). Time elapsed:{dt:.5} seconds. Estimated remaining time:{remaining_time:.5} seconds.')

        self.current += 1
        return nextelem