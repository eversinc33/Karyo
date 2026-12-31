"""Trace optional addresses retain the distinction between disabled and address zero."""

from dataclasses import asdict

import pytest

from karyo import InjectSpec, TraceStopSpec
from karyo._native_loader import _native


@pytest.mark.parametrize("address", [None, 0, 0x140001234])
def test_stop_conversion_preserves_optional_address_and_fields(address):
    stop = TraceStopSpec(
        max_steps=37,
        stop_pcs=[0, 0x140002000],
        stop_pc_hit=3,
        stop_on_write_addr=address,
        stop_on_write_hit=4,
    )
    before = asdict(stop)

    native = stop.to_native()

    assert native.stop_on_write_addr == address
    assert native.max_steps == 37
    assert list(native.stop_pcs) == [0, 0x140002000]
    assert native.stop_pc_hit == 3
    assert native.stop_on_write_hit == 4
    assert asdict(stop) == before


@pytest.mark.parametrize("address", [None, 0, 0x140001234])
def test_native_stop_constructor_accepts_explicit_optional_address(address):
    native = _native.TraceStopSpec(stop_on_write_addr=address)
    assert native.stop_on_write_addr == address


@pytest.mark.parametrize(
    ("factory", "field"),
    [(_native.TraceStopSpec, "stop_on_write_addr"), (_native.InjectSpec, "at_pc")],
)
def test_native_optional_address_can_be_enabled_and_disabled_repeatedly(factory, field):
    native = factory()
    assert getattr(native, field) is None
    for address in [0, None, 0x140001234, None, 0]:
        setattr(native, field, address)
        assert getattr(native, field) == address


@pytest.mark.parametrize(
    ("factory", "field"),
    [(_native.TraceStopSpec, "stop_on_write_addr"), (_native.InjectSpec, "at_pc")],
)
@pytest.mark.parametrize("invalid", ["0", 1.5, [], object(), -1, 1 << 64])
def test_native_optional_address_rejects_invalid_values_without_mutation(factory, field, invalid):
    native = factory()
    setattr(native, field, 0x140001234)
    with pytest.raises(TypeError):
        setattr(native, field, invalid)
    assert getattr(native, field) == 0x140001234


@pytest.mark.parametrize("invalid", ["0", 1.5, [], object(), -1, 1 << 64])
def test_native_stop_constructor_rejects_invalid_optional_address(invalid):
    with pytest.raises(TypeError):
        _native.TraceStopSpec(stop_on_write_addr=invalid)


@pytest.mark.parametrize("kind", ["reg", "mem"])
@pytest.mark.parametrize("address", [None, 0, 0x140001234])
@pytest.mark.parametrize("concrete_value", [None, 0, 19])
def test_inject_conversion_preserves_optional_trigger_and_override(kind, address, concrete_value):
    inject = InjectSpec(
        name="input",
        kind=kind,
        reg_name="rax" if kind == "reg" else "",
        addr=0x140003000 if kind == "mem" else 0,
        concrete_value=concrete_value,
        at_step=7,
        at_pc=address,
        at_pc_hit=2,
        xor_delta=True,
    )
    before = asdict(inject)
    first = inject.to_native()
    first.at_pc = 0x140004000
    first.concrete_value = 99
    first.override_snapshot = not (concrete_value is not None)
    second = inject.to_native()

    assert second is not first
    assert second.at_pc == address
    assert second.concrete_value == (0 if concrete_value is None else concrete_value)
    assert second.override_snapshot == (concrete_value is not None)
    assert second.at_step == 7
    assert second.at_pc_hit == 2
    assert second.xor_delta is True
    assert second.addr == inject.addr
    assert second.reg_name == inject.reg_name
    assert asdict(inject) == before


def test_repeated_stop_conversion_does_not_share_native_or_python_state():
    stop = TraceStopSpec(stop_pcs=[0, 0x140002000], stop_on_write_addr=0)
    before = asdict(stop)
    first = stop.to_native()
    first.stop_pcs = [0x140004000]
    first.stop_on_write_addr = 0x140005000
    first.max_steps = 1
    first.stop_pc_hit = 9
    first.stop_on_write_hit = 8
    second = stop.to_native()

    assert second is not first
    assert second.stop_on_write_addr == 0
    assert list(second.stop_pcs) == before["stop_pcs"]
    assert second.max_steps == before["max_steps"]
    assert second.stop_pc_hit == before["stop_pc_hit"]
    assert second.stop_on_write_hit == before["stop_on_write_hit"]
    assert asdict(stop) == before

    stop.stop_on_write_addr = None
    disabled = stop.to_native()
    assert disabled.stop_on_write_addr is None
    assert second.stop_on_write_addr == 0
    assert first.stop_on_write_addr == 0x140005000
