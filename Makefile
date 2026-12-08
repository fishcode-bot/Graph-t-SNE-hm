CC       ?= gcc
CXX      ?= g++
CILKCXX  ?= /opt/opencilk-3.0.0/bin/clang++

CFLAGS   ?= -O2 -Wall
CXXFLAGS ?= -O3 -Wall -Istarter

MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo "-lmatio")
LDLIBS       := $(MATIO_LIBS) -lm

TARGETS := tsne_seq tsne_pthreads tsne_omp tsne_cilk

all: $(TARGETS)

data.o: starter/data.c starter/data.h
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -c starter/data.c -o data.o

tsne_seq: src/tsne_seq.cpp data.o
	$(CXX) $(CXXFLAGS) src/tsne_seq.cpp data.o -o $@ $(LDLIBS)

tsne_pthreads: src/tsne_pthreads.cpp data.o
	$(CXX) $(CXXFLAGS) -pthread src/tsne_pthreads.cpp data.o -o $@ $(LDLIBS)

tsne_omp: src/tsne_omp.cpp data.o
	$(CXX) $(CXXFLAGS) -fopenmp src/tsne_omp.cpp data.o -o $@ $(LDLIBS)

tsne_cilk: src/tsne_cilk.cpp data.o
	$(CILKCXX) $(CXXFLAGS) -fopencilk src/tsne_cilk.cpp data.o -o $@ $(LDLIBS)

clean:
	rm -f data.o $(TARGETS)

.PHONY: all clean
