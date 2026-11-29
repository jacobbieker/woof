"""Cut WRF v4.8.1's MYNN and Noah WRF-Solar EPS hooks, byte-unmodified.

    python extract.py WRF_ROOT OUT_DIR

Writes two modules, each the driver module's own ``real, private,
parameter`` statement(s) and its Add_/Remove_ pair exactly as they stand:

  eps_pbl_cut.F90  phys/module_pbl_driver.F's (QCLOUD_MIN, QVAPOR_MIN,
                   QKE_MIN) and Add_/Remove_multi_perturb_pbl_perturbations
                   (MYNN, pert_mynn);
  eps_lsm_cut.F90  phys/module_surface_driver.F's (QVAPOR_MIN, SMOIS_MIN,
                   SMOIS_MAX) and Add_/Remove_multi_perturb_lsm_perturbations
                   (Noah, pert_noah).

The FARMS, Deng, Thompson and icloud = 3 hooks are cut by
tools/wrfsolar_eps_wrf471_oracle/extract.py, which build.sh runs on the
same v4.8.1 tree.  Only the module wrapper lines are written here.
"""
import pathlib
import re
import sys

root, out = map(pathlib.Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)


def cut(path, params, add, remove, name):
    text = (root / path).read_text()
    m = re.search(r"(?m)^  real, private, parameter :: .*\n(?:(?:  real, private, parameter :: |      ).*\n)*",
                  text)
    assert m, path
    header = m.group(0)
    assert header.count("parameter") == params, (path, header)
    blocks = []
    for sub in (add, remove):
        m = re.search(rf"(?msi)^   subroutine\s+{sub} \(.*?^ *end subroutine\s+{sub}\n", text)
        assert m, (path, sub)
        blocks.append(m.group(0))
    (out / f"{name}.F90").write_text(
        f"module {name}\n" + header + "contains\n" + "".join(blocks)
        + f"end module {name}\n")
    return sum(len(b.splitlines()) for b in blocks)


n = cut("phys/module_pbl_driver.F", 3,
        "Add_multi_perturb_pbl_perturbations",
        "Remove_multi_perturb_pbl_perturbations", "eps_pbl_cut")
n += cut("phys/module_surface_driver.F", 1,
         "Add_multi_perturb_lsm_perturbations",
         "Remove_multi_perturb_lsm_perturbations", "eps_lsm_cut")
print("cut", n, "driver lines")
