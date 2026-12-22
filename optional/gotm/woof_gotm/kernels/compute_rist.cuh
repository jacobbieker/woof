// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Hans Burchard, Lars Umlauf
// Translated in 2026 to CUDA C++ from GOTM's src/turbulence/compute_rist.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ rk compute_rist(COLUMN_ARGS, rk c1, rk c2, rk c3)
{
    const int turb_method = (int)g[G_TURB_METHOD];
    const int stab_method = (int)g[G_STAB_METHOD];
    const rk cm0_fix = g[G_CM0_FIX];
    const rk prandtl0_fix = g[G_PRANDTL0_FIX];
    const rk cm0 = g[G_CM0];
    int i = 0;
    int j = 0;
    rk cc3 = 0.0;
    rk fc = 0.0;
    rk fp = 0.0;
    rk step = 0.0;
    rk ann = 0.0;
    rk ffc = 0.0;
    rk ffp = 0.0;
    rk ri = 0.0;
    rk rii = 0.0;
    bool converged = false;
    const int nlev = 2;
    bool leave = false;
    rk result = 0.0;
    for (int k = 0; k <= nlev; ++k) V(F_NN, k) = 0.0;
    for (int k = 0; k <= nlev; ++k) V(F_SS, k) = 0.0;
    ri = 0.18000000715255737;
    converged = 1;
    for (j = 0; j <= 100; ++j) {
        rii = ri;
        ann = 0.10000000149011612;
        for (i = 0; i <= 100; ++i) {
            V(F_AN, 1) = ann;
            V(F_AS, 1) = D(V(F_AN, 1), rii);
            if (turb_method == 2) {
                switch (stab_method) {
                case GOTM_CONSTANT: {
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
                    break;
                }
                case GOTM_MUNKANDERSON: {
                    cmue_ma(COLUMN, 2);
                    break;
                }
                case GOTM_SCHUMGERZ: {
                    cmue_sg(COLUMN, 2);
                    break;
                }
                case GOTM_EIFLERSCHRIMPF: {
                    cmue_rf(COLUMN, 2);
                    break;
                }
                }
            } else {
                cmue_d(COLUMN, 2);
            }
            fc = S(S(D(M(V(F_CMUE1, 1), V(F_AN, 1)), rii), M(V(F_CMUE2, 1), V(F_AN, 1))), gotm_powi(cm0, -3));
            V(F_AN, 1) = A(ann, 9.999999717180685e-10);
            V(F_AS, 1) = D(V(F_AN, 1), rii);
            if (turb_method == 2) {
                switch (stab_method) {
                case GOTM_CONSTANT: {
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
                    break;
                }
                case GOTM_MUNKANDERSON: {
                    cmue_ma(COLUMN, 2);
                    break;
                }
                case GOTM_SCHUMGERZ: {
                    cmue_sg(COLUMN, 2);
                    break;
                }
                case GOTM_EIFLERSCHRIMPF: {
                    cmue_rf(COLUMN, 2);
                    break;
                }
                }
            } else {
                cmue_d(COLUMN, 2);
            }
            fp = S(S(D(M(V(F_CMUE1, 1), V(F_AN, 1)), rii), M(V(F_CMUE2, 1), V(F_AN, 1))), gotm_powi(cm0, -3));
            step = -D(fc, D(S(fp, fc), 9.999999717180685e-10));
            ann = A(ann, M(0.5, step));
            if (fabs(step) > 100.0) {
                converged = 0;
                leave = true;
                break;
            }
            if (fabs(step) < 1.000000013351432e-10) break;
        }
        if (leave) break;
        V(F_AN, 1) = ann;
        V(F_AS, 1) = D(V(F_AN, 1), rii);
        if (turb_method == 2) {
            switch (stab_method) {
            case GOTM_CONSTANT: {
                for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
                for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
                break;
            }
            case GOTM_MUNKANDERSON: {
                cmue_ma(COLUMN, 2);
                break;
            }
            case GOTM_SCHUMGERZ: {
                cmue_sg(COLUMN, 2);
                break;
            }
            case GOTM_EIFLERSCHRIMPF: {
                cmue_rf(COLUMN, 2);
                break;
            }
            }
        } else {
            cmue_d(COLUMN, 2);
        }
        cc3 = A(c2, D(M(D(S(c1, c2), rii), V(F_CMUE1, 1)), V(F_CMUE2, 1)));
        ffc = S(cc3, c3);
        rii = A(ri, 9.999999747378752e-05);
        ann = 0.10000000149011612;
        for (i = 0; i <= 100; ++i) {
            V(F_AN, 1) = ann;
            V(F_AS, 1) = D(V(F_AN, 1), rii);
            if (turb_method == 2) {
                switch (stab_method) {
                case GOTM_CONSTANT: {
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
                    break;
                }
                case GOTM_MUNKANDERSON: {
                    cmue_ma(COLUMN, 2);
                    break;
                }
                case GOTM_SCHUMGERZ: {
                    cmue_sg(COLUMN, 2);
                    break;
                }
                case GOTM_EIFLERSCHRIMPF: {
                    cmue_rf(COLUMN, 2);
                    break;
                }
                }
            } else {
                cmue_d(COLUMN, 2);
            }
            fc = S(S(D(M(V(F_CMUE1, 1), V(F_AN, 1)), rii), M(V(F_CMUE2, 1), V(F_AN, 1))), gotm_powi(cm0, -3));
            V(F_AN, 1) = A(ann, 9.999999717180685e-10);
            V(F_AS, 1) = D(V(F_AN, 1), rii);
            if (turb_method == 2) {
                switch (stab_method) {
                case GOTM_CONSTANT: {
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
                    for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
                    break;
                }
                case GOTM_MUNKANDERSON: {
                    cmue_ma(COLUMN, 2);
                    break;
                }
                case GOTM_SCHUMGERZ: {
                    cmue_sg(COLUMN, 2);
                    break;
                }
                case GOTM_EIFLERSCHRIMPF: {
                    cmue_rf(COLUMN, 2);
                    break;
                }
                }
            } else {
                cmue_d(COLUMN, 2);
            }
            fp = S(S(D(M(V(F_CMUE1, 1), V(F_AN, 1)), rii), M(V(F_CMUE2, 1), V(F_AN, 1))), gotm_powi(cm0, -3));
            step = -D(fc, D(S(fp, fc), 9.999999717180685e-10));
            ann = A(ann, M(0.5, step));
            if (fabs(step) > 100.0) {
                converged = 0;
                leave = true;
                break;
            }
            if (fabs(step) < 1.000000013351432e-10) break;
        }
        if (leave) break;
        V(F_AN, 1) = ann;
        V(F_AS, 1) = D(V(F_AN, 1), rii);
        if (turb_method == 2) {
            switch (stab_method) {
            case GOTM_CONSTANT: {
                for (int k = 0; k <= nlev; ++k) V(F_CMUE1, k) = cm0_fix;
                for (int k = 0; k <= nlev; ++k) V(F_CMUE2, k) = D(cm0_fix, prandtl0_fix);
                break;
            }
            case GOTM_MUNKANDERSON: {
                cmue_ma(COLUMN, 2);
                break;
            }
            case GOTM_SCHUMGERZ: {
                cmue_sg(COLUMN, 2);
                break;
            }
            case GOTM_EIFLERSCHRIMPF: {
                cmue_rf(COLUMN, 2);
                break;
            }
            }
        } else {
            cmue_d(COLUMN, 2);
        }
        cc3 = A(c2, D(M(D(S(c1, c2), rii), V(F_CMUE1, 1)), V(F_CMUE2, 1)));
        ffp = S(cc3, c3);
        step = -D(ffc, D(S(ffp, ffc), 9.999999747378752e-05));
        ri = A(ri, M(0.25, step));
        if (fabs(step) > 100.0) {
            converged = 0;
            break;
        }
        if (fabs(step) < 1.000000013351432e-10) break;
    }
    result = ri;
    if (!(converged)) result = (-999.0);
    return result;
}
