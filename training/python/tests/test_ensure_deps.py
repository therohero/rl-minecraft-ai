from ensure_deps import has_kernels, is_old_gpu


def test_old_gpus_need_the_cuda_12_6_wheel():
    assert is_old_gpu("6.1\n")  # GTX 1060
    assert is_old_gpu("8.9\n7.0\n")  # mixed box: the oldest card decides
    assert not is_old_gpu("7.5\n12.0\n")
    assert not is_old_gpu("[N/A]\n")


def test_kernels_cover_later_minor_versions_of_the_same_generation():
    assert has_kernels((6, 1), ["sm_50", "sm_60", "sm_70"])
    assert not has_kernels((6, 1), ["sm_75", "sm_80"])
    assert not has_kernels((7, 0), ["sm_75"])
