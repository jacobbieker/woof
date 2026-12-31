from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from woof.ensemble.packing import CardBudget, pack_members
from woof.ensemble.packing_policy import DEFAULT_ORDINARY_MEMBER_CAP, ordinary_member_policy
from woof.ensemble.request import EnsembleRequest


def _locked(monkeypatch, locked=True):
    monkeypatch.setattr("woof.free_threading.gil_enabled", lambda: locked)


def test_bare_ordinary_request_uses_the_measured_cap_without_rewriting_authority(monkeypatch):
    _locked(monkeypatch)
    request = EnsembleRequest(9)
    original = request.receipt()
    cap, policy = ordinary_member_policy(request, concurrent=True)
    assert cap == DEFAULT_ORDINARY_MEMBER_CAP and cap > 0
    assert policy["source"] == "measured_default"
    assert request.receipt() == original
    assert "max_ordinary_members_per_device" not in original


def test_explicit_caps_win_for_experiments_and_sequential_routes():
    for value in (1, 2, 4, 6):
        request = EnsembleRequest(9, max_ordinary_members_per_device=value)
        for concurrent in (False, True):
            cap, policy = ordinary_member_policy(request, concurrent=concurrent)
            assert cap == value and policy["source"] == "explicit_request"


def test_native_checkpoint_and_single_member_routes_keep_their_existing_policy():
    for request, concurrent in ((EnsembleRequest(9), False), (EnsembleRequest(1), True)):
        cap, policy = ordinary_member_policy(request, concurrent=concurrent)
        assert cap is None and policy["source"] == "existing_memory_admission"


def test_live_memory_fit_remains_stricter_and_no_member_is_dropped(monkeypatch):
    _locked(monkeypatch)
    request = EnsembleRequest(9)
    cap, _ = ordinary_member_policy(request, concurrent=True)
    model = EnsembleMemoryModel((MemoryComponent("model", "state", fixed_bytes=10,
        basis="envelope", evidence="complete symbolic ordinary model"),))
    plan = pack_members(9, (CardBudget(0, 10), CardBudget(1, 1000)), model,
                        batched=False, concurrent_ordinary=True,
                        max_ordinary_members_per_device=cap)
    assert plan.capacities == (1, cap)
    assert [member for batch in plan.batches for member in batch.member_indices] == list(range(9))
    assert all(batch.required_bytes <= batch.available_bytes for batch in plan.batches)
    assert plan.receipt()["max_ordinary_members_per_device"] == cap


def test_wofs_uses_live_memory_capacity_and_retains_explicit_cap():
    request = EnsembleRequest(36, recipe="wofs", member_variants=[{"name": f"member-{i}"} for i in range(36)])
    cap, policy = ordinary_member_policy(request, concurrent=True)
    assert cap is None and policy["source"] == "live_memory_admission"
    model = EnsembleMemoryModel((MemoryComponent("model", "state", fixed_bytes=6),))
    plan = pack_members(36, (CardBudget(0, 84),), model, batched=False,
                        concurrent_ordinary=True, max_ordinary_members_per_device=cap)
    assert plan.capacities == (14,)
    assert [batch.members for batch in plan.batches] == [14, 14, 8]
    assert ordinary_member_policy(EnsembleRequest(36, recipe="wofs",
        member_variants=[{"name": f"member-{i}"} for i in range(36)], max_ordinary_members_per_device=3), concurrent=True)[0] == 3


def test_small_cuda_domains_take_the_measured_small_domain_cap(monkeypatch):
    _locked(monkeypatch)
    from woof.ensemble.packing_policy import SMALL_DOMAIN_CAPS
    request = EnsembleRequest(8)
    for columns, expected in ((2_880, 8), (4_000, 8), (8_000, 4), (12_000, 4)):
        cap, policy = ordinary_member_policy(request, concurrent=True, columns=columns, backend="cuda")
        assert cap == expected and policy["source"] == "measured_small_domain_default"
        assert policy["member_columns"] == columns
    assert [cap for _ceiling, cap in SMALL_DOMAIN_CAPS] == [8, 4]


def test_large_domains_other_backends_and_explicit_caps_keep_their_policy(monkeypatch):
    _locked(monkeypatch)
    request = EnsembleRequest(8)
    for columns, backend in ((32_000, "cuda"), (2_880, "mlx"), (2_880, "host"), (None, "cuda"), (2_880, None)):
        cap, policy = ordinary_member_policy(request, concurrent=True, columns=columns, backend=backend)
        assert cap == DEFAULT_ORDINARY_MEMBER_CAP and policy["source"] == "measured_default"
    explicit = EnsembleRequest(8, max_ordinary_members_per_device=3)
    assert ordinary_member_policy(explicit, concurrent=True, columns=2_880, backend="cuda")[0] == 3
    for concurrent, members in ((False, 8), (True, 1)):
        cap, _ = ordinary_member_policy(EnsembleRequest(members), concurrent=concurrent, columns=2_880, backend="cuda")
        assert cap is None
    wofs = EnsembleRequest(36, recipe="wofs", member_variants=[{"name": f"member-{i}"} for i in range(36)])
    assert ordinary_member_policy(wofs, concurrent=True, columns=2_880, backend="cuda")[0] is None


def test_member_columns_sum_every_domain_and_take_the_largest_member():
    from types import SimpleNamespace as N
    from woof.ensemble.packing_policy import member_columns

    def experiment(*sizes):
        return N(domains=[N(run=N(nx=nx, ny=ny)) for nx, ny in sizes])

    assert member_columns([experiment((60, 48)), experiment((60, 48), (40, 40))]) == 2_880 + 1_600
    assert member_columns([]) is None
    assert member_columns([N()]) is None



def test_free_threaded_python_puts_as_many_members_on_a_card_as_its_memory_holds(monkeypatch):
    # Two at a time was measured under the interpreter lock; the installer's 3.14t ran four default-physics members
    # at once in 32.1 s each against 18.0 s for one, so the cap of two left a card half used.
    _locked(monkeypatch, False)
    request = EnsembleRequest(9)
    cap, policy = ordinary_member_policy(request, concurrent=True)
    assert cap is None and policy["source"] == "live_memory_admission_free_threaded"
    model = EnsembleMemoryModel((MemoryComponent("model", "state", fixed_bytes=10),))
    plan = pack_members(9, (CardBudget(0, 45),), model, batched=False,
                        concurrent_ordinary=True, max_ordinary_members_per_device=cap)
    assert plan.capacities == (4,) and [batch.members for batch in plan.batches] == [4, 4, 1]
    assert ordinary_member_policy(EnsembleRequest(9, max_ordinary_members_per_device=2), concurrent=True)[0] == 2
