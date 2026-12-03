"""WRF default vertical mixing and deposition, dry_dep_driver.F:675-805.

The solver spans all nz mass levels (WRF kte=kde-1), but WRF writes only
kts:kte-1 back. The last mass level stays unchanged, not a fabricated
padding cell. z_at_w has nz+1 interfaces. No undefined WRF padding is read.
See tools/chem_wrf471_oracle/VERTMX-NOTES.md for bounds and conservation.
"""
from __future__ import annotations

import numpy as np
from woof.core.chem_context import ChemAllocation

KEY = 'mixing.vertmx'
LEDGER = 'deposited'
REQUIRES = ('alt','z_at_w','z','dz8w','exch_h')
KERNEL_MODULES = ('chem_vertmx',)
ALLOCATES = (ChemAllocation('vertmx_deposited','rows_2d',restart='serialize',
             description='Accumulated WRF ddmassn; gas mol m-2, aerosol ug m-2'),)


def rows(table):
    return table.rows_for(KEY)


def refusal(cfg):
    """Why this configuration cannot run mixing.vertmx, or None.

    vertmx takes its eddy diffusivity from the PBL scheme's ``exch_h``
    (dry_dep_driver.F:686).  With no PBL scheme nothing writes it, and WRF
    mixes every column with the 1e-6 m2 s-1 floor alone (``ekmfull =
    max(1e-6, exch_h)``, exch_h zero from start_em).  On a mesoscale grid
    chem would then never leave the surface layer while the configuration
    claimed it was mixed, so that is refused.  Under the LES closure
    (diff_opt = 2, km_opt = 2 or 3) the dycore's sub-grid diffusion mixes
    chem in the vertical (woof.core.chem_transport), and vertmx is left
    with WRF's floor and the deposition flux at the ground: that runs, with
    exch_h zero as in WRF.
    """
    if int(getattr(cfg, "bl_pbl_physics", 0)) == 0 and not les_mixing(cfg):
        return ("mixing.vertmx needs a PBL scheme's exch_h "
                "(dry_dep_driver.F:686), and bl_pbl_physics = 0 publishes "
                "none, so chem would stay in the lowest layer; run a PBL "
                "scheme, or the LES closure (diff_opt = 2, km_opt = 2 or 3, "
                "chem_mix2_off false), whose sub-grid diffusion mixes chem")
    return None


def les_mixing(cfg) -> bool:
    """No PBL scheme, and the dycore's 3-D LES closure mixes chem."""
    return (int(getattr(cfg, "bl_pbl_physics", 0)) == 0
            and not getattr(cfg, "chem_mix2_off", False)
            and int(getattr(cfg, "diff_opt", 0)) == 2
            and int(getattr(cfg, "km_opt", 0)) in (2, 3))


def requires(cfg):
    """REQUIRES, less ``exch_h`` under the LES closure (WRF's zero)."""
    return tuple(n for n in REQUIRES if n != 'exch_h' or not les_mixing(cfg))


def _les_exch_h(ctx):
    """WRF's exch_h with no PBL scheme: zero (start_em), kept per state."""
    import cupy as cp
    zero = getattr(ctx.state, "_vertmx_les_exch_h", None)
    alt = ctx.met("alt")
    if zero is None or zero.shape != alt.shape:
        zero = ctx.state._vertmx_les_exch_h = cp.zeros(alt.shape, cp.float32)
    return zero


def init(ctx):
    """Driver allocates zeroed diagnostics; preserve restored accumulation."""
    pass






def launch_vertmx(chem, alt, z_at_w, z, dz8w, exch_h, vd, dt, deposited, *,
                  phase, floor=1e-16, anth_co_kts=None, fire_co_k1=None,
                  anth_pm25_pair=None, anth_pm25=None, sf_urban_physics=0,
                  mixed=None, ekmfull=None, ddmassn=None, enh_frp=None,
                  enh_coef=None):
    """One column thread per row launch, independent of row storage order.

    Optional outputs let the node parity gate measure solver and floor words.
    The process path uses serialized accumulation and omits scratch outputs.
    """
    from woof.core.kernels import get_kernel_int_defines
    if isinstance(chem, np.ndarray):
        raise TypeError(
            "vertical chemistry mixing requires CUDA arrays: NumPy fields "
            "would supply host pointers to the column solver")
    nz,ny,nx=chem.shape
    if nz<11:
        raise ValueError('vertmx needs at least 11 mass levels: WRF mixing floor writes kts+10')
    if any(x.shape!=chem.shape for x in (alt,z,dz8w,exch_h)) or z_at_w.shape!=(nz+1,ny,nx):
        raise ValueError('vertmx mass/w shapes disagree: diffusion would read the wrong interface')
    if phase not in ('gas','aerosol'):
        raise ValueError('vertmx phase must give gas molar or aerosol mass bookkeeping')
    if not np.isfinite(dt) or dt<=0:
        raise ValueError('vertmx dt must be positive and finite: the solver divides by dt')
    optional=(anth_co_kts,fire_co_k1,
              None if anth_pm25_pair is None else anth_pm25_pair[0],
              None if anth_pm25_pair is None else anth_pm25_pair[1],anth_pm25)
    for x in (vd,deposited)+tuple(v for v in optional if v is not None):
        if x.shape!=(ny,nx):
            raise ValueError('vertmx source/velocity/accumulation planes must match columns')
    if (mixed is None)!=(ekmfull is None) or (mixed is None)!=(ddmassn is None):
        raise ValueError('vertmx debug outputs must be supplied together to prevent invalid writes')
    args=(chem,alt,z_at_w,z,dz8w,exch_h,vd,np.float32(dt),np.float32(floor),
          np.int32(phase=='gas'),deposited)+tuple(chem if x is None else x for x in optional)
    args+=tuple(np.int32(x is not None) for x in (anth_co_kts,fire_co_k1,anth_pm25_pair,anth_pm25))
    if (enh_frp is None)!=(enh_coef is None):
        raise ValueError('enh_vermix needs the fire FRP and its diurnal coefficient together')
    for x in (enh_frp,enh_coef):
        if x is not None and x.shape!=(ny,nx):
            raise ValueError('enh_vermix FRP/coefficient planes must match columns')
    args+=(np.int32(sf_urban_physics),np.int32(nz),np.int32(ny*nx),
           chem if mixed is None else mixed,chem if ekmfull is None else ekmfull,
           chem if ddmassn is None else ddmassn,np.int32(mixed is not None),
           vd if enh_frp is None else enh_frp,vd if enh_coef is None else enh_coef,
           np.int32(enh_frp is not None))
    get_kernel_int_defines('chem_vertmx','chem_vertmx',(('CHEM_NZ',nz),))(
        ((ny*nx+127)//128,),(128,),args)


def step(ctx, dt, ktau):
    """chem_driver.F:1046-1047 and dry_dep_driver.F:672,741,765 gates.

    Integration supplies selected source-row planes in physics_fields under
    anth_co_kts, fire_co_k1, anth_pm25_pair, anth_pm25. No source name is
    interpreted here. WRF's CAM microphysics gate is a per-row ownership
    decision at integration; rows(table) must exclude its already-mixed rows.
    """
    if ktau<=2 or getattr(ctx.cfg,'vertmix_onoff',1)<=0:
        return
    if getattr(ctx.cfg,'mynn_chem_vertmx',False) or ctx.physics_fields.get('num_vert_mix',0)!=0:
        return
    f=ctx.physics_fields
    inputs={name:f.get(name) for name in ('anth_co_kts','fire_co_k1','anth_pm25_pair','anth_pm25')}
    # An emission process that owns WRF's emis_ant publishes its level-1
    # planes in ctx.diag under the same names (emission.radm2:
    # dry_dep_driver.F:672-690 reads e_co, e_pm25i and e_pm25j).
    for name in ('anth_co_kts','anth_pm25'):
        if inputs[name] is None and getattr(ctx,'diag',None):
            inputs[name]=ctx.diag.get(name)
    if inputs['anth_pm25_pair'] is None and getattr(ctx,'diag',None):
        pair=(ctx.diag.get('anth_pm25i_kts'),ctx.diag.get('anth_pm25j_kts'))
        if pair[0] is not None and pair[1] is not None:
            inputs['anth_pm25_pair']=pair
    inputs['sf_urban_physics']=getattr(ctx.cfg,'sf_urban_physics',0)
    les=les_mixing(ctx.cfg) and not ctx.has('exch_h')
    met={name:(_les_exch_h(ctx) if les and name=='exch_h' else ctx.met(name)) for name in REQUIRES}
    if getattr(ctx.cfg,'enh_vermix',False):
        inputs['enh_frp']=ctx.diag['fire_frp_mean']
        inputs['enh_coef']=ctx.diag['fire_coef_bb_dc'][0]
    smoke_vd=None
    if int(getattr(ctx.cfg,'aer_drydep_opt',0))==SMOKE_DRYDEP_OPT:
        smoke_vd=smoke_deposition_velocity(ctx.met('ust'),ctx.met('rmol'),ctx.state.qv,
                                           ctx.met('t_phy'),ctx.met('p_phy'))
    for index,row in enumerate(rows(ctx.table)):
        chem=ctx.field(row);vel=ctx.ddvel[ctx.row_index(row)]
        # The fork's smoke velocity serves aerosol rows no deposition
        # process owns (a drydep.sorgam row has its own velocity in ddvel).
        if (smoke_vd is not None and row.phase=='aerosol' and row.drydep is None
                and not any(key.startswith('drydep.') and row.acts_in(key,ctx.table.sets)
                            for key in row.processes)):
            vel=smoke_vd
        accum=ctx.diag['vertmx_deposited'][index]
        launch_vertmx(chem,met['alt'],met['z_at_w'],met['z'],met['dz8w'],met['exch_h'],vel,dt,accum,
                      phase=row.phase,floor=row.floor,**inputs)


#: HRRR v4.1.21 fork ``aer_drydep_opt = 111`` (smoke/dry_dep_driver.F:244-256).
SMOKE_DRYDEP_OPT = 111


def smoke_deposition_velocity(ust, rmol, qv, t_phy, p_phy):
    """The fork's smoke dry deposition velocity (m/s), one GPU pass.

    smoke/dry_dep_driver.F:244-256 with kpart = 500: vd = ust/kpart, times
    1 + (-300 rmol)^0.66667 when rmol < 0, times 1 + 0.37 exp((rh1 - 0.8)/0.2)
    when the lowest level's relative humidity exceeds 0.8, capped at 0.5.
    rh1 is chem_driver's clipped estimate (smoke/chem_driver.F:203-205):
    max(.1, min(.95, qv / (3.80 exp(17.27 (T - 273)/(T - 36)) / (.01 p)))).
    """
    import cupy as cp
    kernel = _smoke_vd_kernel()
    out = cp.empty(ust.shape, dtype=cp.float32)
    kernel(cp.asarray(ust, cp.float32), cp.asarray(rmol, cp.float32),
           cp.asarray(qv[0], cp.float32), cp.asarray(t_phy[0], cp.float32),
           cp.asarray(p_phy[0], cp.float32), out)
    return out


_SMOKE_VD = None


def _smoke_vd_kernel():
    global _SMOKE_VD
    if _SMOKE_VD is None:
        import cupy as cp
        _SMOKE_VD = cp.ElementwiseKernel(
            "float32 ust, float32 rmol, float32 qv, float32 t, float32 p",
            "float32 vd",
            """
            float es = __fmul_rn(3.80f, expf(__fdiv_rn(__fmul_rn(17.27f, __fsub_rn(t, 273.f)),
                                                      __fsub_rn(t, 36.f))));
            float rh = fmaxf(.1f, fminf(.95f, __fdiv_rn(qv, __fdiv_rn(es, __fmul_rn(.01f, p)))));
            float v = __fdiv_rn(ust, 500.f);
            if (rmol < 0.f) v = __fmul_rn(v, __fadd_rn(1.f, powf(__fmul_rn(-300.f, rmol), .66667f)));
            if (rh > .8f) v = __fmul_rn(v, __fadd_rn(1.f, __fmul_rn(.37f, expf(__fdiv_rn(__fsub_rn(rh, .8f), .2f)))));
            vd = fminf(.5f, v);
            """, "gpuwm_smoke_drydep_vd")
    return _SMOKE_VD
