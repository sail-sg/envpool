load("@rules_python//python:defs.bzl", "py_binary")
load("//envpool:requirements.bzl", "requirement")

config_setting(
    name = "linux",
    constraint_values = ["@platforms//os:linux"],
)

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

config_setting(
    name = "linux_arm64",
    constraint_values = [
        "@platforms//cpu:arm64",
        "@platforms//os:linux",
    ],
)

config_setting(
    name = "windows",
    constraint_values = ["@platforms//os:windows"],
)

_SETUP_SRCS = [
    "setup.py",
]

_SETUP_DATA = [
    "README.md",
    "setup.cfg",
    "//envpool",
    "//third_party/gfootball:setup_py_data",
    # Materialize external test inputs outside the wheel's package tree.
    "//third_party/mjlab:testdata",
    "//third_party/mo_gymnasium:testdata",
]

_SETUP_DEPS = [
    requirement("setuptools"),
    requirement("wheel"),
]

filegroup(
    name = "clang_tidy_config",
    srcs = [".clang-tidy"],
)

filegroup(
    name = "setup_cfg",
    srcs = ["setup.cfg"],
    visibility = ["//visibility:public"],
)

py_binary(
    name = "setup",
    srcs = _SETUP_SRCS,
    data = _SETUP_DATA,
    main = "setup.py",
    python_version = "PY3",
    deps = _SETUP_DEPS,
)

[py_binary(
    name = "setup_py" + version.replace(".", ""),
    srcs = _SETUP_SRCS,
    data = _SETUP_DATA,
    main = "setup.py",
    python_version = version,
    tags = ["manual"],
    deps = _SETUP_DEPS,
) for version in [
    "3.12",
    "3.13",
    "3.14",
    "3.15",
]]
