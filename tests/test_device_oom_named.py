from woof.cli import device_out_of_memory_message


def test_memory_error_and_allocation_words_are_named():
    assert "OUT_OF_MEMORY" in device_out_of_memory_message(MemoryError("Out of memory allocating 1,000 bytes"))
    assert "OUT_OF_MEMORY" in device_out_of_memory_message(RuntimeError("cudaErrorMemoryAllocation: out of memory"))


def test_cause_chain_is_searched_and_other_errors_pass():
    try:
        try:
            raise MemoryError("x")
        except MemoryError as inner:
            raise ValueError("wrapped") from inner
    except ValueError as outer:
        assert "OUT_OF_MEMORY" in device_out_of_memory_message(outer)
    assert device_out_of_memory_message(ValueError("nz must be positive")) is None
