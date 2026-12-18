CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
LDFLAGS ?= -lm

PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
DLEXT ?= so

SRCS = sparseinv_sym.c sparseinv_asym.c sparseinv_block.c
TARGET = libsparseinv.$(DLEXT)

all: $(TARGET)

$(TARGET): $(SRCS) sparseinv.h
	$(CC) $(CFLAGS) -fPIC -I. -shared $(SRCS) $(LDFLAGS) -o $(TARGET)

install: $(TARGET)
	mkdir -p $(LIBDIR) $(INCLUDEDIR)
	cp $(TARGET) $(LIBDIR)/
	cp sparseinv.h $(INCLUDEDIR)/

clean:
	rm -f $(TARGET)

.PHONY: all install clean
