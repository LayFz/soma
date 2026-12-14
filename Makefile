# SOMA — Sparse Online Morphing Architecture (Pure-C11 Dual-Hemisphere Cortical Engine)
UNAME_S := $(shell uname -s)
CC      ?= clang
CFLAGS  := -O3 -std=c11 -Wall -Wextra -Werror -fPIC

ifeq ($(UNAME_S),Darwin)
    LIB_EXT  := dylib
    CFLAGS   += -mcpu=native
    LDFLAGS  := -shared -lm
else
    LIB_EXT  := so
    CFLAGS   += -march=native
    LDFLAGS  := -shared -lm
endif

TARGET := soma/libsoma.$(LIB_EXT)

VERIFY_SUITES := \
	benchmarks/verify_soma.py \
	benchmarks/verify_v6_critique.py \
	benchmarks/verify_genesis_emergence.py \
	benchmarks/verify_multiperson_jarvis.py \
	benchmarks/verify_v9_nonlinear_and_callosum.py \
	benchmarks/verify_v10_higher_order_cognition.py \
	benchmarks/verify_v11_bisociation_creativity.py \
	benchmarks/verify_v12_hierarchical_skills_and_tom.py \
	benchmarks/verify_v13_mentor_internalization.py \
	benchmarks/verify_v14_descaffold_autonomy.py \
	benchmarks/benchmark_babi_vs_rag.py \
	benchmarks/benchmark_scaling_laws.py

.PHONY: all build school test test-all endurance paper-data paper-figs whitepaper arxiv-tar autopilot run clean

all: build

build: $(TARGET)

$(TARGET): src/soma.c src/soma.h src/soma_genesis.c src/soma_genesis.h
	$(CC) $(CFLAGS) src/soma.c src/soma_genesis.c -o $(TARGET).tmp $(LDFLAGS)
	mv -f $(TARGET).tmp $(TARGET)
	@ls -lh $(TARGET)

school: build
	python3 soma/school.py

test: build
	python3 benchmarks/verify_soma.py

test-all: build
	@for f in $(VERIFY_SUITES); do \
		echo "=== Running $$f ===" && python3 "$$f" || exit 1; \
	done
	@echo "All 12 SOMA verification & scaling benchmark suites passed!"

endurance: build
	python3 benchmarks/multi_day_endurance.py

paper-data: build
	python3 benchmarks/paper_ablation.py

paper-figs:
	@python3 -c "import matplotlib" 2>/dev/null && python3 paper/generate_figures.py || echo "Using pre-generated vector figures in paper/fig*.pdf"

whitepaper: paper-figs
	cd paper && tectonic soma_arxiv.tex && cp soma_arxiv.pdf SOMA_Whitepaper.pdf && rm -f soma_arxiv.pdf
	@ls -lh paper/SOMA_Whitepaper.pdf

arxiv-tar: paper-figs
	tar -C paper -czf paper/soma_arxiv_submission.tar.gz soma_arxiv.tex references.bib fig1_continual_homeostasis.pdf fig2_wallclock_telemetry.pdf fig3_pathway_latencies.pdf
	@ls -lh paper/soma_arxiv_submission.tar.gz

autopilot: build
	python3 benchmarks/daily_autopilot.py

run: build
	python3 lab/server.py

clean:
	rm -f soma/libsoma.dylib soma/libsoma.so paper/soma_arxiv.pdf
	find . -name "__pycache__" -type d -exec rm -rf {} +
