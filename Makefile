SHELL          = /bin/bash
PROJECT_NAME   = envpool
PROJECT_FOLDER = $(PROJECT_NAME) third_party examples benchmark
PYTHON_FILES   = $(shell find . -type f -name "*.py")
CPP_FILES      = $(shell find $(PROJECT_NAME) -type f -name "*.h" -o -name "*.cc")
BAZEL_FILES    = $(shell find . -type f -name "*BUILD" -o -name "*.bzl" -o -name "MODULE.bazel")
COMMIT_HASH    = $(shell git log -1 --format=%h)
COPYRIGHT      = "Garena Online Private Limited"
BAZELOPT       =
UNAME_S        = $(shell uname -s 2>/dev/null || echo Unknown)
# MSVC expects /D for preprocessor defines, so Bazel test/debug builds need an
# extra Windows-only define to expose ENVPOOL_TEST-gated alignment state.
WINDOWS_ENVPOOL_TEST_DEFINE = $(if $(filter Windows_NT,$(OS)),--cxxopt=/DENVPOOL_TEST,)
# Bazel's Windows test sandbox drops custom environment variables unless they
# are explicitly forwarded, which prevents MuJoCo render tests from seeing the
# Mesa DLL directory configured by CI/local shells.
WINDOWS_BAZEL_TEST_ENV = $(if $(filter Windows_NT,$(OS)),--test_env=ENVPOOL_DLL_DIR --test_env=MESA_GL_VERSION_OVERRIDE --test_env=GALLIUM_DRIVER --test_env=PATH,)
BAZEL          = $(shell command -v bazelisk 2>/dev/null || echo $(HOME)/go/bin/bazelisk)
BAZEL_TEST_TARGETS ?= //...
DATE           = $(shell date "+%Y-%m-%d")
DOCKER_TAG     = $(DATE)-$(COMMIT_HASH)
DOCKER_USER    = trinkle23897
RELEASE_PYTHON ?= $(shell python3 -c 'import sys; print("{}.{}".format(sys.version_info[0], sys.version_info[1]))')
RELEASE_SETUP_TARGET = //:setup_py$(subst .,,$(RELEASE_PYTHON))
PYPI_WHEEL_PLAT ?= manylinux_2_28_x86_64
WHEEL_SIZE_LIMIT_BYTES ?= 100000000
WHEEL_LICENSE_DIR ?=
# Keep EGL/OpenGL on the system GL dispatch stack: MuJoCo's GL loader
# does not recognize auditwheel's renamed EGL library.
AUDITWHEEL_EXCLUDE_LIBS ?= libEGL.so.1 libOpenGL.so.0 libGLdispatch.so.0
AUDITWHEEL_EXCLUDE_FLAGS = $(foreach lib,$(AUDITWHEEL_EXCLUDE_LIBS),--exclude $(lib))
LLVM_VERSION = 22.1.8
CLANG_TIDY_BIN ?= clang-tidy
CLANG_FORMAT_BIN ?= clang-format
PATH           := $(HOME)/go/bin:$(PATH)
CLANG_TIDY_TARGET_RESOLVER = python3 scripts/clang_tidy_targets.py
ifeq ($(OS),Windows_NT)
BAZEL_RUNFILES_SUFFIX = .exe.runfiles
else
BAZEL_RUNFILES_SUFFIX = .runfiles
endif
BAZEL_RUNFILES_REPO = _main
ifeq ($(OS),Windows_NT)
RELEASE_SIZE_BAZELOPT =
else ifeq ($(UNAME_S),Darwin)
RELEASE_SIZE_BAZELOPT =
else ifeq ($(UNAME_S),Linux)
RELEASE_SIZE_BAZELOPT =
else
RELEASE_SIZE_BAZELOPT =
endif
PYPI_WHEEL_PREREQS =
PYPI_WHEEL_REPAIR_COMMAND = mkdir -p wheelhouse && cp "$$CURRENT_WHEEL" wheelhouse/
ifeq ($(UNAME_S),Linux)
PYPI_WHEEL_PREREQS = auditwheel-install
PYPI_WHEEL_REPAIR_COMMAND = python3 -m auditwheel repair --plat $(PYPI_WHEEL_PLAT) $(AUDITWHEEL_EXCLUDE_FLAGS) "$$CURRENT_WHEEL"
endif

# installation

check_install = python3 -c "import $(1)" || (cd && pip3 install $(1) --upgrade && cd -)
check_install_extra = python3 -c "import $(1)" || (cd && pip3 install $(2) --upgrade && cd -)

ruff-install:
	$(call check_install, ruff)

py-format-install:
	$(call check_install, ruff)

mypy-install:
	$(call check_install, mypy)

cpplint-install:
	$(call check_install, cpplint)

clang-format-install:
	python3 -c "from importlib.metadata import version; assert version('clang-format') == '$(LLVM_VERSION)'" || python3 -m pip install "clang-format==$(LLVM_VERSION)"

clang-tidy-install:
	python3 -c "from importlib.metadata import version; assert version('clang-tidy') == '$(LLVM_VERSION)'" || python3 -m pip install "clang-tidy==$(LLVM_VERSION)"

doxygen-install:
	command -v doxygen || (if command -v sudo >/dev/null 2>&1; then sudo apt-get update && sudo apt-get install -y doxygen; else apt-get update && apt-get install -y doxygen; fi)

go-install:
	command -v go || sudo apt-get install -y golang-go

bazel-install: go-install
	command -v bazelisk || go install github.com/bazelbuild/bazelisk@latest

buildifier-install: go-install
	command -v buildifier || go install github.com/bazelbuild/buildtools/buildifier@latest

addlicense-install: go-install
	command -v addlicense || go install github.com/google/addlicense@latest

doc-install: doxygen-install
	$(call check_install_extra, doc8, "doc8>=2")
	$(call check_install, setuptools)
	$(call check_install, pbr)
	$(call check_install, sphinx)
	$(call check_install, sphinx_rtd_theme)
	$(call check_install, breathe)

spelling-install: doc-install spelling-system-install
	$(call check_install_extra, sphinxcontrib.spelling, sphinxcontrib.spelling pyenchant)

spelling-system-install:
	python3 -c "import ctypes.util, sys; sys.exit(0 if ctypes.util.find_library('enchant-2') or ctypes.util.find_library('enchant') else 1)" || \
	([ "$$(uname -s)" = "Linux" ] && \
	if command -v sudo >/dev/null 2>&1; then \
	  sudo apt-get update && sudo apt-get install -y libenchant-2-dev; \
	else \
	  apt-get update && apt-get install -y libenchant-2-dev; \
	fi && \
	python3 -c "import ctypes.util, sys; sys.exit(0 if ctypes.util.find_library('enchant-2') or ctypes.util.find_library('enchant') else 1)")

auditwheel-install:
	$(call check_install_extra, auditwheel, auditwheel patchelf)

release-system-install:
	if command -v dnf >/dev/null 2>&1; then \
		perl -MCompress::Zlib -e1 >/dev/null 2>&1 || \
			(dnf install -y --disablerepo=epel perl-IO-Compress && dnf clean all); \
	fi

# python style / lint

ruff: ruff-install
	ruff check $(PYTHON_FILES)

py-format: py-format-install
	ruff format --check $(PYTHON_FILES)

mypy: mypy-install
	mypy $(PROJECT_NAME)

# c++ linter

cpplint: cpplint-install
	cpplint $(CPP_FILES)

clang-format: clang-format-install
	$(CLANG_FORMAT_BIN) --style=file -i $(CPP_FILES) -n --Werror

# bazel file linter

buildifier: buildifier-install
	buildifier -r -lint=warn $(BAZEL_FILES)

# bazel build/test

bazel-pip-requirement-dev:
	cd third_party/pip_requirements && (cmp -s requirements.txt requirements-dev-lock.txt || (rm -f requirements.txt && cp -f requirements-dev-lock.txt requirements.txt))

bazel-pip-requirement-release:
	cd third_party/pip_requirements && (cmp -s requirements.txt requirements-release-lock.txt || (rm -f requirements.txt && cp -f requirements-release-lock.txt requirements.txt))

clang-tidy: clang-tidy-install bazel-pip-requirement-dev
	set -eo pipefail; \
	targets="$${CLANG_TIDY_TARGETS:-$$($(CLANG_TIDY_TARGET_RESOLVER) | tr '\n' ' ')}"; \
	if [ -z "$$targets" ]; then \
		echo "No clang-tidy-relevant C++ changes detected; skipping."; \
		exit 0; \
	fi; \
	echo "Running clang-tidy on: $$targets"; \
	$(BAZEL) build $(BAZELOPT) $$targets --config=clang-tidy --config=test \
		--action_env=ENVPOOL_CLANG_TIDY_BIN=$$(command -v $(CLANG_TIDY_BIN))

bazel-debug: bazel-install bazel-pip-requirement-dev
	$(BAZEL) run $(BAZELOPT) //:setup --config=debug -- bdist_wheel
	mkdir -p dist
	cp bazel-bin/setup$(BAZEL_RUNFILES_SUFFIX)/$(BAZEL_RUNFILES_REPO)/dist/*.whl ./dist

bazel-build: bazel-install bazel-pip-requirement-dev
	$(BAZEL) run $(BAZELOPT) //:setup --config=test -- bdist_wheel
	mkdir -p dist
	cp bazel-bin/setup$(BAZEL_RUNFILES_SUFFIX)/$(BAZEL_RUNFILES_REPO)/dist/*.whl ./dist

bazel-release: bazel-install bazel-pip-requirement-release release-system-install
	$(BAZEL) run $(BAZELOPT) --config=release $(RELEASE_SIZE_BAZELOPT) $(RELEASE_SETUP_TARGET) -- bdist_wheel
	mkdir -p dist
	cp bazel-bin/$(subst //:,,$(RELEASE_SETUP_TARGET))$(BAZEL_RUNFILES_SUFFIX)/$(BAZEL_RUNFILES_REPO)/dist/*.whl ./dist

bazel-test: bazel-install bazel-pip-requirement-dev
	$(BAZEL) test --test_output=all $(BAZELOPT) $(WINDOWS_ENVPOOL_TEST_DEFINE) $(WINDOWS_BAZEL_TEST_ENV) --config=test --spawn_strategy=local --color=yes -- $(BAZEL_TEST_TARGETS)

bazel-coverage: bazel-install bazel-pip-requirement-dev
	$(BAZEL) coverage --combined_report=lcov --instrument_test_targets --test_output=errors $(BAZELOPT) $(WINDOWS_ENVPOOL_TEST_DEFINE) --config=test --spawn_strategy=local --color=yes -- $(BAZEL_TEST_TARGETS)

bazel-clean: bazel-install
	$(BAZEL) clean --expunge

# documentation

addlicense: addlicense-install
	addlicense -c $(COPYRIGHT) -l apache -y 2026 -check $(PROJECT_FOLDER)

docstyle: doc-install
	doc8 docs && cd docs && make html SPHINXOPTS="-W"

doc: doc-install
	cd docs && make html && cd _build/html && python3 -m http.server

spelling: spelling-install
	cd docs && make spelling SPHINXOPTS="-W"

doc-clean:
	cd docs && make clean

doc-benchmark:
	pandoc benchmark/README.md --from markdown --to rst -s -o docs/content/benchmark.rst --columns 1000
	cd benchmark && ./plot.py --suffix png && mv *.png ../docs/_static/images/throughput

lint: buildifier ruff py-format clang-format cpplint clang-tidy mypy docstyle spelling

format: py-format-install clang-format-install buildifier-install addlicense-install
	ruff check --fix $(PYTHON_FILES)
	ruff format $(PYTHON_FILES)
	$(CLANG_FORMAT_BIN) -style=file -i $(CPP_FILES)
	buildifier -r -lint=fix $(BAZEL_FILES)
	addlicense -c $(COPYRIGHT) -l apache -y 2026 $(PROJECT_FOLDER)

# Build docker images

docker-ci:
	docker build --network=host -t $(PROJECT_NAME):$(DOCKER_TAG) -f docker/dev.dockerfile .
	echo successfully build docker image with tag $(PROJECT_NAME):$(DOCKER_TAG)

docker-ci-push: docker-ci
	docker tag $(PROJECT_NAME):$(DOCKER_TAG) $(DOCKER_USER)/$(PROJECT_NAME):$(DOCKER_TAG)
	docker push $(DOCKER_USER)/$(PROJECT_NAME):$(DOCKER_TAG)

docker-ci-launch: docker-ci
	docker run --network=host -v /home/ubuntu:/home/github-action --shm-size=4gb -it $(PROJECT_NAME):$(DOCKER_TAG) bash

docker-dev: docker-ci
	docker run --network=host -v /:/host -v $(shell pwd):/app -v $(HOME)/.cache:/root/.cache --shm-size=4gb -it $(PROJECT_NAME):$(DOCKER_TAG) zsh

docker-release:
	docker build --network=host -t $(PROJECT_NAME)-release:$(DOCKER_TAG) -f docker/release.dockerfile .
	echo successfully build docker image with tag $(PROJECT_NAME)-release:$(DOCKER_TAG)

docker-release-push: docker-release
	docker tag $(PROJECT_NAME)-release:$(DOCKER_TAG) $(DOCKER_USER)/$(PROJECT_NAME)-release:$(DOCKER_TAG)
	docker push $(DOCKER_USER)/$(PROJECT_NAME)-release:$(DOCKER_TAG)

docker-release-launch: docker-release
	docker run --network=host -v /:/host -v $(shell pwd):/app -v $(HOME)/.cache:/root/.cache --shm-size=4gb -it $(PROJECT_NAME)-release:$(DOCKER_TAG) zsh

pypi-wheel: $(PYPI_WHEEL_PREREQS) bazel-release
	rm -rf wheelhouse
	CURRENT_WHEEL=$$(ls -Art dist/*.whl | tail -n 1); \
	$(PYPI_WHEEL_REPAIR_COMMAND)
	python3 scripts/optimize_wheel.py $(if $(WHEEL_LICENSE_DIR),--license-dir "$(WHEEL_LICENSE_DIR)",) wheelhouse/*.whl
	python3 scripts/check_wheel_size.py --limit-bytes $(WHEEL_SIZE_LIMIT_BYTES) wheelhouse/*.whl

release-test1:
	tmpdir=$$(python3 -c 'import tempfile; print(tempfile.mkdtemp(prefix="envpool-release-test-"))'); \
	cd "$$tmpdir" || exit 1; \
	status=0; \
	PYTHONPATH= python3 "$(CURDIR)/scripts/release_installed_wheel_smoke.py" --source-root "$(CURDIR)" || status=1; \
	for test in envpool/make_test.py envpool/jumanji/jumanji_registry_test.py envpool/mujoco/locomotion/locomotion_test.py envpool/mujoco/mjlab/mjlab_test.py; do \
		PYTHONPATH= ENVPOOL_WHEEL_TEST=1 ENVPOOL_MJLAB_TEST_MOTION="$(CURDIR)/bazel-bin/third_party/mjlab/generated/testdata/motion.npz" python3 "$(CURDIR)/$$test" || status=1; \
	done; \
	exit $$status

release-test2:
	cd examples || exit 1; \
	status=0; \
	for test in make_env.py env_step.py; do python3 "$$test" || status=1; done; \
	PYTHONPATH= python3 heuristic --episodes 1 || status=1; \
	PYTHONPATH= python3 heuristic --atari --atari-steps 900 --episodes 1 || status=1; \
	exit $$status

PROCGEN_QT_RUNTIME ?= present

release-test-procgen-qt:
	PYTHONPATH= python3 scripts/release_procgen_qt_smoke.py --qt-runtime $(PROCGEN_QT_RUNTIME)

release-test:
	$(MAKE) -k release-test1 release-test2 release-test-procgen-qt
