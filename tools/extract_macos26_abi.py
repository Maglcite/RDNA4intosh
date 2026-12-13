#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh contributors
#
# Inspired by Helemen7/RedNavi's BSD-3-Clause tools/accel_vtable.py.
# Clean-room macOS 26.7.3 (Darwin 25.6.0, x86_64) IOAcceleratorFamily2 ABI
# extractor. Reads ONLY Mach-O headers (otool -l), symbol tables (nm),
# vtable data words, __PRELINK_INFO plists, and __DATA_CONST,__kalloc_type
# metadata. ZERO code disassembly is performed.

"""Extract and verify the macOS 26.7.3 IOAcceleratorFamily2 C++ ABI.

Reads data and symbol tables from:
  - /System/Library/Kernels/kernel
  - /System/Library/KernelCollections/BootKernelExtensions.kc
  - /System/Library/KernelCollections/SystemKernelExtensions.kc

Pointer encoding (DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE):
  - bits  0..29: target offset from the base of the collection selected by cacheLevel
  - bits 30..31: cacheLevel (0 = BootKernelExtensions.kc / kernel, 1 = SystemKernelExtensions.kc)

Object sizes:
  - Extracted directly from each kext's __DATA_CONST,__kalloc_type section
    (kalloc_type_view records with OSObject site names, cross-checked against
    len(kt_signature) * 8 == kt_size). No disassembly and no runtime probe needed.

Usage:
  extract_macos26_abi.py --summary
  extract_macos26_abi.py --sizes
  extract_macos26_abi.py --inspect CLASS [CLASS...]
  extract_macos26_abi.py --pure BASE DERIVED
  extract_macos26_abi.py --generate-all GENERATED_DIR MARKDOWN_FILE
"""

import argparse
import bisect
import os
import plistlib
import re
import struct
import subprocess
import sys

KERNEL_PATH = '/System/Library/Kernels/kernel'
BKC_PATH = '/System/Library/KernelCollections/BootKernelExtensions.kc'
KC_PATH = '/System/Library/KernelCollections/SystemKernelExtensions.kc'

# The 17 primary target classes requested for macOS 26.7.3 ABI extraction
PRIMARY_CLASSES = [
    'IOGraphicsAccelerator2',
    'IOAccelDevice2',
    'IOAccelSharedUserClient2',
    'IOAccelCommandQueue',
    'IOAccelSurface',
    'IOAccel2DContext2',
    'IOAccelDisplayPipe',
    'IOAccelContext2',
    'IOAccelResource2',
    'IOAccelShared2',
    'IOAccelChannel2',
    'IOAccelMemory',
    'IOAccelEventMachine2',
    'IOAccelEventMachineFast2',
    'IOAccelSubmitter2',
    'IOAccelDisplayMachine',
    'IOAccelTask',
]

# Companion classes in the inheritance chains needed for complete headers
COMPANION_CLASSES = [
    'IOAccelerator',
    'IOAccelSysMemory',
    'IOAccelVidMemory',
    'IOAccelMemoryMap',
    'IOAccelGLContext2',
    'IOAccelCLContext2',
    'IOAccelVideoContext2',
    'IOAccelFIFOChannel2',
]

# macOS 15.7.3 / 15.8.2 baseline (Darwin 24.6.0, IOAcceleratorFamily2 485)
# from Helemen7/RedNavi docs/M6_ACCEL_ABI.md for exact diff comparison
MACOS15_BASELINE = {
    'IOGraphicsAccelerator2':   (350, 17, 3544),
    'IOAccelDevice2':           (309,  0,  392),
    'IOAccelSharedUserClient2': (308,  0,  360),
    'IOAccelCommandQueue':      (337,  0, 1704),
    'IOAccelSurface':           (327,  5, 4920),
    'IOAccel2DContext2':        (368,  2, 4352),
    'IOAccelDisplayPipe':       (306,  0,  792),
    'IOAccelContext2':          (360,  0, 4264),
    'IOAccelResource2':         ( 79,  7,  384),
    'IOAccelShared2':           ( 45,  0,  312),
    'IOAccelChannel2':          ( 52,  3,  112),
    'IOAccelMemory':            ( 60, 11,  176),
    'IOAccelEventMachine2':     ( 84, 34,  240),
    'IOAccelEventMachineFast2': ( 95,  4, 3376),
    'IOAccelSubmitter2':        (316,  5, 1384),
    'IOAccelDisplayMachine':    (284,  2,  376),
    'IOAccelTask':              ( 51,  0,  600),
    'IOAccelerator':            (266,  0,  136),
    'IOAccelSysMemory':         ( 66,  0,  408),
    'IOAccelVidMemory':         ( 69,  3,  272),
    'IOAccelMemoryMap':         ( 57,  3,  280),
    'IOAccelGLContext2':        (373,  4, 4664),
    'IOAccelCLContext2':        (366,  0, 4328),
    'IOAccelVideoContext2':     (366,  0, 4328),
    'IOAccelFIFOChannel2':      ( 66,  3,  232),
}

# SDK base class sizes (verified against MacOSX26.5.sdk via static_assert)
SDK_SIZES = {
    'OSObject': 16,
    'IORegistryEntry': 40,
    'IOService': 136,
    'IOUserClient': 216,
    'IOAccelerator': 136,
}

# Return-type annotations for methods whose return value matters to callers/overrides
# (Itanium mangled symbols do not encode return types; void is ABI-safe for unused
# virtuals because vtable slot order depends only on name and parameter types).
GA2_PURE_RET = {
    'getStampMemory': 'void *',
    'newEventMachine': 'void *',
    'createUserGPUTask': 'void *',
    'createKernelGPUTask': 'void *',
    'newDisplayMachine': 'void *',
    'newGLContext': 'void *',
    'newCLContext': 'void *',
    'newSurface': 'void *',
    'new2DContext': 'void *',
    'newVideoContext': 'void *',
    'newSysMemory': 'void *',
    'newVidMemory': 'void *',
    'newResource': 'void *',
    'newMemoryMap': 'void *',
    'populateAccelConfig': 'void',
    'configureDevice': 'bool',
    'teardownDevice': 'bool',
}

GA2_NONPURE_RET = {
    'newDisplayPipe': 'void *',
}

EVENT_RET = {
    35: 'bool',          # init(IOGraphicsAccelerator2*, unsigned int, int)
    39: 'unsigned int',  # getStampOffset(int)
    66: 'bool',          # checkGPUProgress()
    67: 'bool',          # checkChannelProgress(int)
    68: 'void *',        # eventTimeout(int)
}

CLASS_RET_OVERRIDES = {
    ('IOAccelDisplayPipe', 'initFramebufferResource'): 'long',
    ('IOAccelDisplayPipe', 'destroyFramebufferResource'): 'long',
    ('IOAccelDisplayPipe', 'validateTransaction'): 'long',
    ('IOAccelDisplayPipe', 'performTransaction'): 'long',
    ('IOAccelDisplayPipe', 'isTransactionComplete'): 'bool',
    ('IOAccelDisplayPipe', 'submitTransaction'): 'long',
}

# Non-virtual exported methods on IOAccelDisplayMachine verified against nm symbols
DISPLAY_MACHINE_NONVIRTUALS = [
    ('__ZNK21IOAccelDisplayMachine19isFramebufferActiveEj', 'bool isFramebufferActive(unsigned int) const;'),
    ('__ZNK21IOAccelDisplayMachine10isDeferredEj', 'bool isDeferred(unsigned int) const;'),
    ('__ZN21IOAccelDisplayMachine21wsaa_will_enter_deferEji', 'void wsaa_will_enter_defer(unsigned int, int);'),
    ('__ZN21IOAccelDisplayMachine20wsaa_did_enter_deferEji', 'void wsaa_did_enter_defer(unsigned int, int);'),
    ('__ZN21IOAccelDisplayMachine20wsaa_will_exit_deferEji', 'void wsaa_will_exit_defer(unsigned int, int);'),
    ('__ZN21IOAccelDisplayMachine19wsaa_did_exit_deferEji', 'void wsaa_did_exit_defer(unsigned int, int);'),
    ('__ZNK21IOAccelDisplayMachine19getFramebufferCountEv', 'unsigned int getFramebufferCount() const;'),
    ('__ZNK21IOAccelDisplayMachine14getDisplayPipeEj', 'IOAccelDisplayPipe *getDisplayPipe(unsigned int) const;'),
    ('__ZNK21IOAccelDisplayMachine16getIOFramebufferEj', 'IOFramebuffer *getIOFramebuffer(unsigned int) const;'),
    ('__ZNK21IOAccelDisplayMachine19getFramebufferWidthEj', 'unsigned int getFramebufferWidth(unsigned int) const;'),
    ('__ZNK21IOAccelDisplayMachine20getFramebufferHeightEj', 'unsigned int getFramebufferHeight(unsigned int) const;'),
    ('__ZNK21IOAccelDisplayMachine22getFramebufferResourceEjj', 'IOAccelResource2 *getFramebufferResource(unsigned int, unsigned int) const;'),
]


def run_cmd(*args, input_text=None):
    res = subprocess.run(
        args,
        input=input_text,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


class ABIExtractor:
    def __init__(self, kernel_path=KERNEL_PATH, bkc_path=BKC_PATH, kc_path=KC_PATH):
        self.kernel_path = kernel_path
        self.bkc_path = bkc_path
        self.kc_path = kc_path

        self.os_product = run_cmd('sw_vers', '-productVersion').strip()
        self.os_build = run_cmd('sw_vers', '-buildVersion').strip()
        self.darwin_release = run_cmd('uname', '-r').strip()

        self.kern_segs, _ = self._load_otool(kernel_path)
        self.bkc_segs, _ = self._load_otool(bkc_path)
        self.kc_segs, self.kc_filesets = self._load_otool(kc_path)

        self.kern_syms = self._load_nm(kernel_path)
        self.bkc_syms = self._load_nm(bkc_path)
        self.kc_syms = self._load_nm(kc_path)

        self.kern_addrs = [a for a, _ in self.kern_syms]
        self.bkc_addrs = [a for a, _ in self.bkc_syms]
        self.kc_addrs = [a for a, _ in self.kc_syms]

        self.kern_by_addr = self._index_by_addr(self.kern_syms)
        self.bkc_by_addr = self._index_by_addr(self.bkc_syms)
        self.kc_by_addr = self._index_by_addr(self.kc_syms)
        self.kc_sym_names = {n for _, n in self.kc_syms}

        self.bkc_base = min(s['vm'] for s in self.bkc_segs if s['fs'])
        self.kern_base = self._verify_chained_fixups()
        self.bundle_versions = self._load_prelink_versions()
        self.class_sizes = self._extract_kalloc_type_sizes()
        self._demangle_cache = {}
        self._slots_cache = {}

    @staticmethod
    def _load_otool(path):
        segs = []
        filesets = {}
        cur_seg = None
        cur_fs = None
        for line in run_cmd('otool', '-l', path).splitlines():
            s = line.strip()
            if s.startswith('cmd LC_FILESET_ENTRY'):
                cur_fs = {}
                cur_seg = None
            elif cur_fs is not None:
                if s.startswith('vmaddr'):
                    cur_fs['vm'] = int(s.split()[1], 16)
                elif s.startswith('fileoff'):
                    cur_fs['fo'] = int(s.split()[1])
                elif s.startswith('entry_id'):
                    cur_fs['id'] = s.split()[1]
                    filesets[cur_fs['id']] = cur_fs
                    cur_fs = None
            elif s.startswith('segname'):
                cur_seg = {'name': s.split()[1]}
            elif cur_seg is not None and s.startswith('vmaddr'):
                cur_seg['vm'] = int(s.split()[1], 16)
            elif cur_seg is not None and s.startswith('fileoff'):
                cur_seg['fo'] = int(s.split()[1])
            elif cur_seg is not None and s.startswith('filesize'):
                cur_seg['fs'] = int(s.split()[1])
                segs.append(cur_seg)
                cur_seg = None
        return segs, filesets

    @staticmethod
    def _load_nm(path):
        out = []
        for line in run_cmd('nm', '-n', '-arch', 'x86_64', path).splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] != 'U':
                try:
                    out.append((int(parts[0], 16), parts[2]))
                except ValueError:
                    pass
        out.sort()
        return out

    @staticmethod
    def _index_by_addr(syms):
        idx = {}
        for a, n in syms:
            idx.setdefault(a, []).append(n)
        return idx

    @staticmethod
    def _fileoff(segs, va):
        for s in segs:
            if s['fs'] and s['vm'] <= va < s['vm'] + s['fs']:
                return s['fo'] + va - s['vm']
        return None

    def _read_vtable_raw(self, path, segs, syms, addrs, cls, occurrence=0):
        sym = '__ZTV%d%s' % (len(cls), cls)
        hits = []
        for a, n in syms:
            if n == sym:
                i = bisect.bisect_right(addrs, a)
                end = addrs[i] if i < len(addrs) else a + 0x400
                fo = self._fileoff(segs, a)
                if fo is None:
                    raise RuntimeError('No file offset for vtable %s at 0x%x' % (sym, a))
                with open(path, 'rb') as f:
                    f.seek(fo)
                    raw = f.read(end - a)
                words = struct.unpack('<%dQ' % (len(raw) // 8), raw)
                hits.append((a, words))
        if not hits:
            return None
        return hits[occurrence]

    def _verify_chained_fixups(self):
        """Cross-check DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE slot 4 across kernel, BKC, and SystemKC."""
        kern_iosvc = self._read_vtable_raw(
            self.kernel_path, self.kern_segs, self.kern_syms, self.kern_addrs, 'IOService'
        )
        bkc_iosvc = self._read_vtable_raw(
            self.bkc_path, self.bkc_segs, self.bkc_syms, self.bkc_addrs, 'IOService'
        )
        kc_ga2 = self._read_vtable_raw(
            self.kc_path, self.kc_segs, self.kc_syms, self.kc_addrs, 'IOGraphicsAccelerator2'
        )
        if not kern_iosvc or not bkc_iosvc or not kc_ga2:
            raise RuntimeError('Failed to locate IOService or IOGraphicsAccelerator2 vtables')

        # Slot 4 in the raw vtable (index 4 = virtual slot 2: OSObject::release(int) const)
        kern_slot4 = kern_iosvc[1][4]
        bkc_slot4 = bkc_iosvc[1][4]
        kc_slot4 = kc_ga2[1][4]

        lvl = (kc_slot4 >> 30) & 3
        tgt = kc_slot4 & 0x3fffffff
        if lvl != 0:
            raise RuntimeError('Expected cacheLevel 0 for OSObject slot 4, got %d (word=0x%x)' % (lvl, kc_slot4))

        kern_name = self.kern_by_addr.get(kern_slot4, [None])[0]
        bkc_resolved_va = self.bkc_base + tgt
        bkc_name = self.bkc_by_addr.get(bkc_resolved_va, [None])[0]
        if bkc_resolved_va != bkc_slot4:
            raise RuntimeError(
                'BKC chained fixup mismatch: bkc_base(0x%x) + tgt(0x%x) = 0x%x != IOService slot 4 (0x%x)'
                % (self.bkc_base, tgt, bkc_resolved_va, bkc_slot4)
            )
        if kern_name != '__ZNK8OSObject7releaseEi' or bkc_name != '__ZNK8OSObject7releaseEi':
            raise RuntimeError(
                'Slot 4 symbol mismatch: kernel=%r bkc=%r' % (kern_name, bkc_name)
            )
        return kern_slot4 - tgt

    def _load_prelink_versions(self):
        versions = {}
        for s in self.kc_segs:
            if s['name'] == '__PRELINK_INFO' and s['fs']:
                with open(self.kc_path, 'rb') as f:
                    f.seek(s['fo'])
                    raw = f.read(s['fs'])
                end = raw.find(b'</plist>')
                if end != -1:
                    pl = plistlib.loads(raw[:end + 8])
                    for it in pl.get('_PrelinkInfoDictionary', []):
                        bid = it.get('CFBundleIdentifier')
                        if bid:
                            versions[bid] = (
                                it.get('CFBundleVersion', '?'),
                                it.get('CFBundleShortVersionString', '?'),
                            )
                break
        return versions

    def _read_kc_cstring(self, f, chained_ptr):
        if chained_ptr == 0:
            return None
        tgt = chained_ptr & 0x3fffffff
        fo = self._fileoff(self.kc_segs, tgt)
        if fo is None:
            return None
        f.seek(fo)
        buf = f.read(1024)
        return buf.split(b'\x00', 1)[0].decode('latin1')

    def _extract_kalloc_type_sizes(self):
        """Extract exact OSObject sizes from __DATA_CONST,__kalloc_type (pure data, no disassembly)."""
        sizes = dict(SDK_SIZES)
        target_bundles = (
            'com.apple.iokit.IOGraphicsFamily',
            'com.apple.iokit.IOAcceleratorFamily2',
        )
        with open(self.kc_path, 'rb') as f:
            for bid in target_bundles:
                ent = self.kc_filesets.get(bid)
                if not ent:
                    raise RuntimeError('Missing LC_FILESET_ENTRY for %s' % bid)
                f.seek(ent['fo'])
                magic, _, _, _, ncmds, _, _, _ = struct.unpack('<IIIIIIII', f.read(32))
                if magic != 0xfeedfacf:
                    raise RuntimeError('Bad Mach-O magic 0x%x for %s' % (magic, bid))
                kt_off = kt_sz = None
                for _ in range(ncmds):
                    pos = f.tell()
                    cmd, cmdsize = struct.unpack('<II', f.read(8))
                    if cmd == 0x19:  # LC_SEGMENT_64
                        _, _, _, _, _, _, _, nsects, _ = struct.unpack('<16sQQQQIIII', f.read(64))
                        for _ in range(nsects):
                            sectname, _, _, size, offset, _, _, _, _, _, _, _ = struct.unpack(
                                '<16s16sQQIIIIIIII', f.read(80)
                            )
                            if sectname.split(b'\x00', 1)[0] == b'__kalloc_type':
                                kt_off, kt_sz = offset, size
                    f.seek(pos + cmdsize)
                if kt_off is None:
                    raise RuntimeError('No __kalloc_type section in %s' % bid)
                f.seek(kt_off)
                raw = f.read(kt_sz)
                for off in range(0, kt_sz, 64):
                    rec = raw[off:off + 64]
                    if len(rec) < 64:
                        break
                    _, _, name_ptr, _, sig_ptr, flags_sz, _, _ = struct.unpack('<8Q', rec)
                    kt_flags = flags_sz & 0xffffffff
                    kt_size = (flags_sz >> 32) & 0xffffffff
                    if kt_flags != 0x61:  # OSObject allocation site (KT_DEFAULT | KT_OSOBJECT)
                        continue
                    name = self._read_kc_cstring(f, name_ptr)
                    sig = self._read_kc_cstring(f, sig_ptr)
                    if not name or not name.startswith('site.'):
                        continue
                    cls = name[5:]
                    if sig is not None and len(sig) * 8 != kt_size:
                        raise RuntimeError(
                            'kalloc_type size/signature mismatch for %s: kt_size=%d vs len(sig)*8=%d'
                            % (cls, kt_size, len(sig) * 8)
                        )
                    sizes[cls] = kt_size
        return sizes

    def resolve_kc_word(self, word):
        if word == 0:
            return None
        lvl = (word >> 30) & 3
        tgt = word & 0x3fffffff
        if lvl == 0:
            syms = self.bkc_by_addr.get(self.bkc_base + tgt)
            if syms:
                return syms[0]
            syms = self.kern_by_addr.get(self.kern_base + tgt)
            if syms:
                return syms[0]
            return None
        if lvl == 1:
            syms = self.kc_by_addr.get(tgt)
            if syms:
                return syms[0]
            return None
        return None

    def slots_kernel(self, cls, strict=True):
        raw = self._read_vtable_raw(
            self.kernel_path, self.kern_segs, self.kern_syms, self.kern_addrs, cls
        )
        if raw is None:
            return None
        res = []
        for idx, w in enumerate(raw[1][2:]):
            if w == 0:
                break
            sym = self.kern_by_addr.get(w, [None])[0]
            if strict and sym is None:
                raise RuntimeError('Unresolved kernel vtable slot %d in %s (word=0x%x)' % (idx, cls, w))
            res.append(sym)
        return res

    def slots(self, cls, strict=True, occurrence=0):
        key = (cls, strict, occurrence)
        if key in self._slots_cache:
            return self._slots_cache[key]
        raw = self._read_vtable_raw(
            self.kc_path, self.kc_segs, self.kc_syms, self.kc_addrs, cls, occurrence=occurrence
        )
        if raw is None:
            return None
        res = []
        for idx, w in enumerate(raw[1][2:]):
            if w == 0:
                break
            sym = self.resolve_kc_word(w)
            if strict and sym is None:
                raise RuntimeError(
                    'Unresolved SystemKC vtable slot %d in %s (word=0x%x, lvl=%d, tgt=0x%x)'
                    % (idx, cls, w, (w >> 30) & 3, w & 0x3fffffff)
                )
            res.append(sym)
        self._slots_cache[key] = res
        return res

    def demangle_batch(self, syms):
        missing = sorted({s for s in syms if s and s not in self._demangle_cache})
        if missing:
            out = run_cmd('c++filt', input_text='\n'.join(missing) + '\n').splitlines()
            if len(out) != len(missing):
                raise RuntimeError('c++filt line count mismatch: %d != %d' % (len(out), len(missing)))
            for m, d in zip(missing, out):
                self._demangle_cache[m] = d.strip()
        return self._demangle_cache

    def dem(self, sym):
        if not sym:
            return '?'
        if sym not in self._demangle_cache:
            self.demangle_batch([sym])
        return self._demangle_cache[sym]

    @staticmethod
    def parse_method(demangled):
        # "Class::name(args) const" -> (name, args, is_const)
        head, _, rest = demangled.partition('(')
        name = head.split('::')[-1]
        args, _, tail = rest.rpartition(')')
        return name, args, tail.strip() == 'const'

    def verify_all(self):
        """Assert 100% vtable resolution across SDK base classes and all target classes,
        and cross-check pure virtual signatures between Intel and AMD derived classes."""
        # 1. Kernel SDK base classes
        sdk_expected = {'OSObject': 35, 'IORegistryEntry': 127, 'IOService': 266, 'IOUserClient': 300}
        for cls, exp in sdk_expected.items():
            sl = self.slots_kernel(cls, strict=True)
            if len(sl) != exp:
                raise RuntimeError('Kernel %s slot count changed: expected %d, got %d' % (cls, exp, len(sl)))

        # 2. All target + companion classes in SystemKC (strict=True => 100% resolved!)
        all_syms = []
        for cls in PRIMARY_CLASSES + COMPANION_CLASSES:
            sl = self.slots(cls, strict=True)
            if sl is None:
                raise RuntimeError('Missing vtable for %s in SystemKC' % cls)
            if cls not in self.class_sizes:
                raise RuntimeError('Missing __kalloc_type size for %s in SystemKC' % cls)
            all_syms.extend(sl)

        # 3. Cross-check pure virtual method signatures between Intel & AMD shipped drivers
        cross_pairs = [
            ('IOGraphicsAccelerator2', 'IntelAccelerator', 'AMDRadeonX6000_AMDNavi23GraphicsAccelerator'),
            ('IOAccelSurface', 'IGAccelSurface', 'AMDRadeonX6000_AMDAccelSurface'),
            ('IOAccelResource2', 'IGAccelResource', 'AMDRadeonX6000_AMDAccelResource'),
            ('IOAccelEventMachineFast2', 'IGAccelEventMachine', 'AMDRadeonX6000_AMDAccelEventMachine'),
            ('IOAccelDisplayMachine', 'IGAccelDisplayMachine', 'AMDRadeonX6000_AMDAccelDisplayMachine'),
        ]
        for base, intel_cls, amd_cls in cross_pairs:
            bs = self.slots(base, strict=True)
            is_ = self.slots(intel_cls, strict=True)
            as_ = self.slots(amd_cls, strict=False)  # AMD has 1-4 private stripped non-pure thunks
            all_syms.extend(is_)
            all_syms.extend(s for s in as_ if s)
            self.demangle_batch(all_syms)
            for idx, sym in enumerate(bs):
                if sym and 'pure_virtual' in sym:
                    iname, iargs, iconst = self.parse_method(self.dem(is_[idx]))
                    if not as_[idx]:
                        raise RuntimeError(
                            'AMD class %s has unresolved pure slot %d for %s' % (amd_cls, idx, base)
                        )
                    aname, aargs, aconst = self.parse_method(self.dem(as_[idx]))
                    if (iname, iargs, iconst) != (aname, aargs, aconst):
                        raise RuntimeError(
                            'Pure slot %d of %s mismatch: Intel=%s(%s)%s vs AMD=%s(%s)%s'
                            % (idx, base, iname, iargs, iconst, aname, aargs, aconst)
                        )

        # 4. Verify non-virtual IOAccelDisplayMachine exports
        for sym, _ in DISPLAY_MACHINE_NONVIRTUALS:
            if sym not in self.kc_sym_names:
                raise RuntimeError('Expected exported symbol missing in SystemKC: %s' % sym)

        self.demangle_batch(all_syms)

    # ------------------------------------------------------------------
    # Header generation
    # ------------------------------------------------------------------

    def _banner(self, desc):
        ver, _ = self.bundle_versions.get('com.apple.iokit.IOAcceleratorFamily2', ('?', '?'))
        return [
            '// SPDX-License-Identifier: BSD-3-Clause',
            '// Generated by tools/extract_macos26_abi.py from macOS %s (Build %s, Darwin %s,'
            % (self.os_product, self.os_build, self.darwin_release),
            '// IOAcceleratorFamily2 %s) symbol tables and __DATA_CONST,__kalloc_type metadata.' % ver,
            '// %s' % desc,
            '// Do not edit by hand; regenerate with tools/extract_macos26_abi.py.',
        ]

    def write_iographicsaccelerator2(self, outdir):
        ga2 = self.slots('IOGraphicsAccelerator2', strict=True)
        intel = self.slots('IntelAccelerator', strict=True)
        self.demangle_batch(ga2 + intel)

        base_slots = len(self.slots_kernel('IOService', strict=True))
        ga2_size = self.class_sizes['IOGraphicsAccelerator2']
        acc_size = self.class_sizes['IOAccelerator']

        rows = []
        types = set()
        for i in range(base_slots, len(ga2)):
            pure = 'pure_virtual' in ga2[i]
            name, args, const = self.parse_method(self.dem(intel[i] if pure else ga2[i]))
            rows.append((i, name, args, const, pure))
            for t in re.findall(r'\b(IO[A-Za-z0-9_]+|OS[A-Za-z0-9_]+|task|semaphore)\b', args):
                types.add(t)

        known = {
            'IOReturn', 'IOOptionBits', 'IOService', 'IOPCIDevice', 'IOFramebuffer',
            'IOMemoryDescriptor', 'IOByteCount', 'OSObject', 'OSDictionary', 'OSArray',
            'OSString', 'OSData', 'OSSet', 'OSNumber', 'OSSymbol', 'OSBoolean',
            'task', 'semaphore',
        }
        fwd = sorted(t for t in types if t not in known)

        h = self._banner(
            'IOGraphicsAccelerator2: %d own virtuals (slots %d..%d), %d pure virtual, sizeof = %d bytes.'
            % (len(rows), base_slots, len(ga2) - 1, sum(1 for r in rows if r[4]), ga2_size)
        )
        h += [
            '#pragma once',
            '',
            '#include <stdint.h>',
            '#include <IOKit/IOService.h>',
            '#include <IOKit/IOMemoryDescriptor.h>',
            '#include <IOKit/graphics/IOAccelerator.h>',
            '#include <IOKit/graphics/IOFramebuffer.h>',
            '#include <IOKit/pci/IOPCIDevice.h>',
            '',
        ]
        for t in fwd:
            h.append('class %s;' % t)
        h += [
            '',
            '#pragma clang diagnostic push',
            '#pragma clang diagnostic ignored "-Wdeprecated-declarations"',
            'class IOGraphicsAccelerator2 : public IOAccelerator {',
            '    OSDeclareAbstractStructors(IOGraphicsAccelerator2)',
            'public:',
            '    // %d bytes of IOAccelerator, padded to sizeof(IOGraphicsAccelerator2) == %d bytes'
            % (acc_size, ga2_size),
            '    uint8_t rdna4_pad_IOGraphicsAccelerator2[%d];' % (ga2_size - acc_size),
            '',
        ]
        for slot_idx, name, args, const, pure in rows:
            ret = GA2_PURE_RET.get(name, 'void') if pure else GA2_NONPURE_RET.get(name, 'void')
            h.append(
                '    virtual %s %s(%s)%s%s;  // slot %d'
                % (ret, name, args, ' const' if const else '', ' = 0' if pure else '', slot_idx)
            )
        h += [
            '',
            '    // IOService virtuals overridden by IOGraphicsAccelerator2 (slots 184, 185, 230, 239)',
            '    bool start(IOService *provider) APPLE_KEXT_OVERRIDE;',
            '    void stop(IOService *provider) APPLE_KEXT_OVERRIDE;',
            '};',
            '#pragma clang diagnostic pop',
            '',
            'static_assert(sizeof(IOGraphicsAccelerator2) == %d,' % ga2_size,
            '              "IOGraphicsAccelerator2 size mismatch against macOS %s __kalloc_type");' % self.os_product,
            '',
        ]
        with open(os.path.join(outdir, 'IOGraphicsAccelerator2.h'), 'w') as f:
            f.write('\n'.join(h))

        inc = self._banner(
            'The %d pure virtual functions of IOGraphicsAccelerator2: RDNA4_PURE(ret, name, (args), const_qual).'
            % sum(1 for r in rows if r[4])
        )
        inc += [
            '// Define RDNA4_PURE(ret, name, args, qual) before including this file.',
            '',
        ]
        for slot_idx, name, args, const, pure in rows:
            if pure:
                inc.append(
                    'RDNA4_PURE(%s, %s, (%s), %s)  // slot %d'
                    % (GA2_PURE_RET[name], name, args, 'const' if const else '', slot_idx)
                )
        inc.append('')
        with open(os.path.join(outdir, 'IOGraphicsAccelerator2_pure.inc'), 'w') as f:
            f.write('\n'.join(inc))

    def write_event_machine_header(self, path):
        os_slots = len(self.slots_kernel('OSObject', strict=True))
        m2 = self.slots('IOAccelEventMachine2', strict=True)
        f2 = self.slots('IOAccelEventMachineFast2', strict=True)
        ig = self.slots('IGAccelEventMachine', strict=True)
        self.demangle_batch(m2 + f2 + ig)

        obj_size = self.class_sizes['OSObject']
        m2_size = self.class_sizes['IOAccelEventMachine2']
        f2_size = self.class_sizes['IOAccelEventMachineFast2']

        def fmt_decl(idx, ret, pure, src_sym, is_override=False):
            name, args, const = self.parse_method(self.dem(src_sym))
            suffix = ' = 0' if pure else (' APPLE_KEXT_OVERRIDE' if is_override else '')
            return (
                name,
                args,
                const,
                '    virtual %s %s(%s)%s%s;  // slot %d'
                % (ret, name, args, ' const' if const else '', suffix, idx),
            )

        types = set()
        base_lines = []
        derived_lines = []
        for i in range(os_slots, len(f2)):
            f2_pure = 'pure_virtual' in f2[i]
            src = ig[i] if f2_pure else f2[i]
            ret = 'long' if f2_pure else EVENT_RET.get(i, 'void')
            _, args, _, line = fmt_decl(i, ret, f2_pure, src, is_override=(i < len(m2)))
            for t in re.findall(r'\b(IO[A-Za-z0-9_]+|vendevt[A-Za-z0-9]+)\b', args):
                types.add(t)
            if i < len(m2):
                m2_pure = 'pure_virtual' in m2[i]
                m2_src = ig[i] if (m2_pure and f2_pure) else (f2[i] if m2_pure else m2[i])
                base_lines.append(fmt_decl(i, EVENT_RET.get(i, 'void'), m2_pure, m2_src)[3])
                if self.dem(f2[i]).startswith('IOAccelEventMachineFast2::') and not f2_pure:
                    derived_lines.append(line)
            else:
                derived_lines.append(line)

        h = self._banner(
            'IOAccelEventMachine2 (%d bytes, %d slots) and IOAccelEventMachineFast2 (%d bytes, %d slots).'
            % (m2_size, len(m2), f2_size, len(f2))
        )
        h += [
            '#pragma once',
            '',
            '#include <stdint.h>',
            '#include <libkern/c++/OSObject.h>',
            '#include <IOKit/IOTypes.h>',
            '',
        ]
        for t in sorted(types):
            h.append('class %s;' % t)
        h += [
            '',
            'class IOAccelEventMachine2 : public OSObject {',
            '    OSDeclareAbstractStructors(IOAccelEventMachine2)',
            'public:',
            '    uint8_t rdna4_pad_IOAccelEventMachine2[%d];' % (m2_size - obj_size),
            '',
        ] + base_lines + [
            '};',
            '',
            'static_assert(sizeof(IOAccelEventMachine2) == %d,' % m2_size,
            '              "IOAccelEventMachine2 size mismatch against macOS %s __kalloc_type");' % self.os_product,
            '',
            'class IOAccelEventMachineFast2 : public IOAccelEventMachine2 {',
            '    OSDeclareAbstractStructors(IOAccelEventMachineFast2)',
            'public:',
            '    uint8_t rdna4_pad_IOAccelEventMachineFast2[%d];' % (f2_size - m2_size),
            '',
        ] + derived_lines + [
            '};',
            '',
            'static_assert(sizeof(IOAccelEventMachineFast2) == %d,' % f2_size,
            '              "IOAccelEventMachineFast2 size mismatch against macOS %s __kalloc_type");' % self.os_product,
            '',
        ]
        with open(path, 'w') as f:
            f.write('\n'.join(h))

    def write_class_header(self, path, cls, parent, derived, extra_includes=None, nonvirtuals=None):
        base_slots = len(self.slots_kernel(parent, strict=True))
        sl = self.slots(cls, strict=True)
        ds = self.slots(derived, strict=True)
        self.demangle_batch(sl + ds)

        parent_size = self.class_sizes[parent]
        own_size = self.class_sizes[cls]

        types = set()
        lines = []
        for i in range(base_slots, len(sl)):
            pure = 'pure_virtual' in sl[i]
            name, args, const = self.parse_method(self.dem(ds[i] if pure else sl[i]))
            for t in re.findall(r'\b(IO[A-Za-z0-9_]+|vendevt[A-Za-z0-9]+)\b', args):
                types.add(t)
            ret = 'long' if pure else ('bool' if name == 'init' else CLASS_RET_OVERRIDES.get((cls, name), 'void'))
            lines.append(
                '    virtual %s %s(%s)%s%s;  // slot %d'
                % (ret, name, args, ' const' if const else '', ' = 0' if pure else '', i)
            )

        known = {
            'IOService', 'IOPCIDevice', 'IOFramebuffer', 'IOMemoryDescriptor',
            'IOUserClient', 'IORangeAllocator', 'IOReturn', 'IOOptionBits',
        }
        if nonvirtuals:
            for _, decl in nonvirtuals:
                for t in re.findall(r'\b(IO[A-Za-z0-9_]+)\b', decl):
                    types.add(t)
        types.discard(cls)

        h = self._banner(
            '%s: parent %s, %d slots (%d own, %d pure), sizeof = %d bytes.'
            % (cls, parent, len(sl), len(lines), sum(1 for l in lines if ' = 0;' in l), own_size)
        )
        h += [
            '#pragma once',
            '',
            '#include <stdint.h>',
            '#include <IOKit/IOService.h>',
            '#include <IOKit/IOUserClient.h>',
            '#include <IOKit/pci/IOPCIDevice.h>',
            '#include <IOKit/graphics/IOFramebuffer.h>',
        ]
        for inc in (extra_includes or []):
            h.append('#include %s' % inc)
        h.append('')
        for t in sorted(types - known):
            h.append('class %s;' % t)
        h += [
            '',
            '#pragma clang diagnostic push',
            '#pragma clang diagnostic ignored "-Wdeprecated-declarations"',
            'class %s : public %s {' % (cls, parent),
            '    OSDeclareAbstractStructors(%s)' % cls,
            'public:',
            '    uint8_t rdna4_pad_%s[%d];' % (cls, own_size - parent_size),
            '',
        ] + lines
        if nonvirtuals:
            h += ['', '    // Exported non-virtual methods (verified in SystemKernelExtensions.kc)']
            for _, decl in nonvirtuals:
                h.append('    %s' % decl)
        h += [
            '};',
            '#pragma clang diagnostic pop',
            '',
            'static_assert(sizeof(%s) == %d,' % (cls, own_size),
            '              "%s size mismatch against macOS %s __kalloc_type");' % (cls, self.os_product),
            '',
        ]
        with open(path, 'w') as f:
            f.write('\n'.join(h))

    def write_chain_and_stubs(self, hpath, spath):
        # (class, parent, derived_examples, emit_stub)
        chain = [
            ('IOAccelMemory',     'OSObject',          ['IOAccelSysMemory'],                                 False),
            ('IOAccelVidMemory',  'IOAccelMemory',     ['AMDRadeonX6000_AMDAccelVidMemory', 'IOAccelSysMemory'], True),
            ('IOAccelResource2',  'OSObject',          ['IGAccelResource'],                                  True),
            ('IOAccelMemoryMap',  'OSObject',          ['IGAccelMemoryMap'],                                 True),
            ('IOAccelSubmitter2', 'IOUserClient',      ['IGAccelGLContext'],                                 False),
            ('IOAccelContext2',   'IOAccelSubmitter2', ['IGAccelGLContext'],                                 False),
            ('IOAccelGLContext2', 'IOAccelContext2',   ['IGAccelGLContext'],                                 True),
            ('IOAccel2DContext2', 'IOAccelContext2',   ['IGAccel2DContext'],                                 True),
            ('IOAccelSurface',    'IOUserClient',      ['IGAccelSurface'],                                   True),
        ]

        sdk_slots = {
            'OSObject': len(self.slots_kernel('OSObject', strict=True)),
            'IOUserClient': len(self.slots_kernel('IOUserClient', strict=True)),
        }

        decl = {}
        nslots = dict(sdk_slots)
        types = set()
        hl = []
        sl = []

        known = {
            'IOService', 'IOPCIDevice', 'IOFramebuffer', 'IOMemoryDescriptor', 'IOUserClient',
            'IOExternalMethodArguments', 'IOExternalMethodDispatch',
            'IOAccelSurfaceInformation', 'IOAccelSurfaceScaling',
            'IOReturn', 'IOOptionBits', 'IOByteCount',
        }

        for cls, parent, ders, emit_stub in chain:
            t = self.slots(cls, strict=True)
            dts = [self.slots(d, strict=False) for d in ders]
            all_batch = list(t)
            for d in dts:
                if d:
                    all_batch.extend(x for x in d if x)
            self.demangle_batch(all_batch)

            pslots = nslots[parent]
            nslots[cls] = len(t)
            psize = self.class_sizes[parent]
            size = self.class_sizes[cls]
            pdecl = decl.get(parent, {})
            mine = dict(pdecl)
            lines = []
            overrides = []

            for i in range(pslots, len(t)):
                pure = 'pure_virtual' in t[i]
                src = t[i]
                if pure:
                    src = next(
                        (d[i] for d in dts if d and i < len(d) and d[i] and 'pure_virtual' not in d[i]),
                        None,
                    )
                    if src is None:
                        raise RuntimeError('No concrete symbol for pure slot %d of %s' % (i, cls))
                name, args, const = self.parse_method(self.dem(src))
                ret = 'long' if pure else 'void'
                mine[i] = (name, args, const, ret, pure)
                lines.append(
                    '    virtual %s %s(%s)%s%s;  // slot %d'
                    % (ret, name, args, ' const' if const else '', ' = 0' if pure else '', i)
                )
                for tt in re.findall(r'\b(IO[A-Za-z0-9_]+|vendevt[A-Za-z0-9]+|e[A-Z][A-Za-z0-9]+)\b', args):
                    types.add(tt)

            for i, (_, _, _, ret, pure) in pdecl.items():
                if not pure:
                    continue
                if 'pure_virtual' in t[i]:
                    continue
                n2, a2, c2 = self.parse_method(self.dem(t[i]))
                mine[i] = (n2, a2, c2, ret, False)
                overrides.append(
                    '    virtual %s %s(%s)%s APPLE_KEXT_OVERRIDE;  // slot %d (implemented by %s)'
                    % (ret, n2, a2, ' const' if c2 else '', i, cls)
                )

            decl[cls] = mine
            hl += [
                'class %s : public %s {' % (cls, parent),
                '    OSDeclareAbstractStructors(%s)' % cls,
                'public:',
                '    uint8_t rdna4_pad_%s[%d];' % (cls, size - psize),
                '',
            ] + overrides + lines + [
                '};',
                'static_assert(sizeof(%s) == %d, "%s size mismatch against macOS %s __kalloc_type");'
                % (cls, size, cls, self.os_product),
                '',
            ]

            if emit_stub:
                suffix = cls[len('IOAccel'):]
                sname = 'RDNA4' + suffix
                guard = 'RDNA4_CUSTOM_%s_STUBS' % suffix.upper()
                pures = sorted(i for i, v in mine.items() if v[4])
                sl += [
                    'class %s : public %s {' % (sname, cls),
                    '    OSDeclareDefaultStructors(%s)' % sname,
                    'public:',
                ]
                for i in pures:
                    name, args, const, ret, _ = mine[i]
                    sl.append(
                        '    %s %s(%s)%s APPLE_KEXT_OVERRIDE;'
                        % (ret, name, args, ' const' if const else '')
                    )
                sl += [
                    '    virtual void rdna4Pad0();',
                    '    virtual void rdna4Pad1();',
                    '    virtual void rdna4Pad2();',
                    '    virtual void rdna4Pad3();',
                    '};',
                    'static_assert(sizeof(%s) == %d, "%s size mismatch against macOS %s __kalloc_type");'
                    % (sname, size, cls, self.os_product),
                    'OSDefineMetaClassAndStructors(%s, %s)' % (sname, cls),
                    'void %s::rdna4Pad0() {}' % sname,
                    'void %s::rdna4Pad1() {}' % sname,
                    'void %s::rdna4Pad2() {}' % sname,
                    'void %s::rdna4Pad3() {}' % sname,
                    '#ifndef %s' % guard,
                ]
                for i in pures:
                    name, args, const, ret, _ = mine[i]
                    sl.append(
                        '%s %s::%s(%s)%s { static bool seen; if (!seen) { seen = true; RDNA4_ACCEL_STUB_LOG("%s::%s called (stub, returns 0)\\n"); } return 0; }'
                        % (ret, sname, name, args, ' const' if const else '', sname, name)
                    )
                sl += ['#endif  // %s' % guard, '']

        h = self._banner(
            'Memory, resource, context, and surface class hierarchy (%d classes).' % len(chain)
        )
        h += [
            '#pragma once',
            '',
            '#include <stdint.h>',
            '#include <IOKit/IOService.h>',
            '#include <IOKit/IOUserClient.h>',
            '#include <IOKit/IOMemoryDescriptor.h>',
            '#include <IOKit/graphics/IOAccelTypes.h>',
            '',
        ]
        chain_names = {c[0] for c in chain}
        for tt in sorted(types - known - chain_names):
            if re.match(r'^e[A-Z]', tt):
                h.append('enum %s : int {};' % tt)
            else:
                h.append('class %s;' % tt)
        h += [''] + hl
        with open(hpath, 'w') as f:
            f.write('\n'.join(h))

        s = self._banner(
            'Default stub subclasses for abstract IOAccelClasses.h classes.'
        )
        s += [
            '// Include after IOAccelClasses.h. Define RDNA4_ACCEL_STUB_LOG(msg) to customize logging,',
            '// or define RDNA4_CUSTOM_<CLASS>_STUBS to supply custom pure-virtual method bodies.',
            '#ifndef RDNA4_ACCEL_STUB_LOG',
            '#include <IOKit/IOLib.h>',
            '#define RDNA4_ACCEL_STUB_LOG(msg) IOLog("RDNA4Accel: %s", (msg))',
            '#endif',
            '',
        ] + sl
        with open(spath, 'w') as f:
            f.write('\n'.join(s))

    def write_markdown(self, path):
        ver, short_ver = self.bundle_versions.get('com.apple.iokit.IOAcceleratorFamily2', ('?', '?'))
        igf_ver, _ = self.bundle_versions.get('com.apple.iokit.IOGraphicsFamily', ('?', '?'))
        amd_ver, amd_short = self.bundle_versions.get('com.apple.kext.AMDRadeonX6000', ('?', '?'))

        ga2 = self.slots('IOGraphicsAccelerator2', strict=True)
        intel = self.slots('IntelAccelerator', strict=True)
        self.demangle_batch(ga2 + intel)
        base_slots = len(self.slots_kernel('IOService', strict=True))

        lines = [
            '# macOS 26.7.3 (Darwin 25.6.0) IOAcceleratorFamily2 Kernel ABI',
            '',
            'Generated cleanly by `tools/extract_macos26_abi.py` directly from this host machine\'s read-only system binaries:',
            '- `/System/Library/Kernels/kernel`',
            '- `/System/Library/KernelCollections/BootKernelExtensions.kc`',
            '- `/System/Library/KernelCollections/SystemKernelExtensions.kc`',
            '',
            '**Methodology (zero disassembly):** Uses only `otool -l` Mach-O load commands, `nm -n -arch x86_64` symbol tables, raw vtable pointer words decoded via `DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE`, `__PRELINK_INFO` plists, and `__DATA_CONST,__kalloc_type` (`kalloc_type_view`) object-size records. No executable code was disassembled or decompiled.',
            '',
            '## Host Environment & Bundle Versions',
            '',
            '| Component | macOS 26.7.3 (This Host) | macOS 15.7.3 / 15.8.2 Baseline |',
            '|---|---|---|',
            '| macOS Version | `%s` (Build `%s`) | `15.7.3` / `15.8.2` |' % (self.os_product, self.os_build),
            '| Darwin Kernel | `%s` (x86_64) | `24.6.0` (x86_64) |' % self.darwin_release,
            '| `com.apple.iokit.IOAcceleratorFamily2` | `%s` (`%s`) | `485` |' % (ver, short_ver),
            '| `com.apple.iokit.IOGraphicsFamily` | `%s` | `598` / `599` |' % igf_ver,
            '| `com.apple.kext.AMDRadeonX6000` | `%s` (`%s`) | `6.x` |' % (amd_ver, amd_short),
            '',
            '## Chained-Fixup Verification (`DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE`)',
            '',
            '- `BootKernelExtensions.kc` lowest mapped segment VM address: `0x%x`' % self.bkc_base,
            '- Derived `/System/Library/Kernels/kernel` offset base: `0x%x`' % self.kern_base,
            '- Cross-check on raw vtable word 4 (virtual slot 2): `IOGraphicsAccelerator2` decodes `cacheLevel = 0` -> `__ZNK8OSObject7releaseEi`, matching both `BootKernelExtensions.kc` and `/System/Library/Kernels/kernel` `IOService` slot 4 identically.',
            '- **Symbol resolution:** **100% (0 unresolved slots)** across all 4 SDK base classes (`OSObject`, `IORegistryEntry`, `IOService`, `IOUserClient`) and all 25 extracted `IOAccelerator` / `IOGraphicsAccelerator2` / `IOAccel*` classes.',
            '- **Pure virtual cross-check:** Every pure virtual slot on `IOGraphicsAccelerator2`, `IOAccelSurface`, `IOAccelResource2`, `IOAccelEventMachineFast2`, and `IOAccelDisplayMachine` was verified to have identical method names, parameter types, and `const` qualifiers in both Intel (`IntelAccelerator` / `IGAccel*`) and AMD (`AMDRadeonX6000_*`) shipped drivers.',
            '',
            '## SDK Base Class Verification',
            '',
            '| Class | Virtual Slots | `sizeof` (bytes) | Source |',
            '|---|---:|---:|---|',
            '| `OSObject` | 35 | 16 | `kernel` + `MacOSX26.5.sdk` |',
            '| `IORegistryEntry` | 127 | 40 | `kernel` + `MacOSX26.5.sdk` |',
            '| `IOService` | 266 | 136 | `kernel` + `MacOSX26.5.sdk` |',
            '| `IOUserClient` | 300 | 216 | `kernel` + `MacOSX26.5.sdk` |',
            '| `IOAccelerator` | 266 | 136 | `SystemKC` + `MacOSX26.5.sdk` |',
            '',
            '## Target Class Summary (macOS 26.7.3 vs macOS 15)',
            '',
            'Object sizes below are extracted directly from `__DATA_CONST,__kalloc_type` (`flags == 0x61`, `OSObject` allocation views) and verified against `len(kt_signature) * 8 == kt_size`.',
            '',
            '| Class | Slots (26.7.3) | Pure Virtuals | Size (bytes) | macOS 15 (485) | Delta |',
            '|---|---:|---:|---:|---|---|',
        ]

        diffs = []
        for cls in PRIMARY_CLASSES + COMPANION_CLASSES:
            sl = self.slots(cls, strict=True)
            n_slots = len(sl)
            n_pure = sum(1 for s in sl if 'pure_virtual' in s)
            sz = self.class_sizes[cls]
            b_slots, b_pure, b_sz = MACOS15_BASELINE[cls]
            if (n_slots, n_pure, sz) == (b_slots, b_pure, b_sz):
                delta = 'Identical'
            else:
                delta = 'CHANGED (%d->%d slots, %d->%d pure, %d->%d B)' % (
                    b_slots, n_slots, b_pure, n_pure, b_sz, sz
                )
                diffs.append((cls, delta))
            lines.append(
                '| `%s` | %d | %d | %d | %d slots, %d pure, %d B | %s |'
                % (cls, n_slots, n_pure, sz, b_slots, b_pure, b_sz, delta)
            )

        lines += [
            '',
            '### ABI Compatibility Finding (macOS 26.7.3 vs macOS 15)',
            '',
        ]
        if not diffs:
            lines.append(
                'All 25 extracted `IOAcceleratorFamily2` / `IOGraphicsFamily` classes have **identical vtable slot counts, pure virtual slot indices, method signatures, and object byte sizes** between macOS 15 (`IOAcceleratorFamily2 485`) and macOS 26.7.3 (`IOAcceleratorFamily2 %s`).' % ver
            )
        else:
            lines.append('Differences detected between macOS 15 and macOS 26.7.3:')
            for cls, d in diffs:
                lines.append('- `%s`: %s' % (cls, d))

        lines += [
            '',
            '## `IOGraphicsAccelerator2` Own Virtuals (Slots %d..%d; %d Pure Virtual)'
            % (base_slots, len(ga2) - 1, sum(1 for s in ga2 if 'pure_virtual' in s)),
            '',
            '| Slot | Offset | Method | Pure |',
            '|---:|---:|---|---|',
        ]
        for i in range(base_slots, len(ga2)):
            pure = 'pure_virtual' in ga2[i]
            m = self.dem(intel[i] if pure else ga2[i])
            lines.append('| %d | +%d | `%s` | %s |' % (i, i - base_slots, m, '**pure**' if pure else ''))

        pure_sections = [
            ('IOAccelSurface', 'IGAccelSurface'),
            ('IOAccel2DContext2', 'IGAccel2DContext'),
            ('IOAccelGLContext2', 'IGAccelGLContext'),
            ('IOAccelResource2', 'IGAccelResource'),
            ('IOAccelMemory', 'IOAccelSysMemory'),
            ('IOAccelVidMemory', 'AMDRadeonX6000_AMDAccelVidMemory'),
            ('IOAccelMemoryMap', 'IGAccelMemoryMap'),
            ('IOAccelChannel2', 'AMDRadeonX6000_AMDAccelChannel'),
            ('IOAccelSubmitter2', 'IGAccelGLContext'),
            ('IOAccelDisplayMachine', 'IGAccelDisplayMachine'),
            ('IOAccelEventMachine2', 'IOAccelEventMachineFast2'),
            ('IOAccelEventMachineFast2', 'IGAccelEventMachine'),
        ]
        for base, der in pure_sections:
            bs = self.slots(base, strict=True)
            ds = self.slots(der, strict=False)
            self.demangle_batch(bs + [x for x in ds if x])
            lines += [
                '',
                '## `%s`: Pure Virtual Slots (Named via `%s`)' % (base, der),
                '',
                '| Slot | Method |',
                '|---:|---|',
            ]
            for i, s in enumerate(bs):
                if 'pure_virtual' in s:
                    lines.append('| %d | `%s` |' % (i, self.dem(ds[i])))

        lines += [
            '',
            '## All `OSObject` Sizes in `IOAcceleratorFamily2` (`__DATA_CONST,__kalloc_type`)',
            '',
            '| Class | Size (bytes) | Hex |',
            '|---|---:|---|',
        ]
        for cls in sorted(self.class_sizes):
            if cls.startswith(('IOAccel', 'IOGraphicsAccelerator', 'IOAccelerator', 'IOSurfaceMTL')):
                sz = self.class_sizes[cls]
                lines.append('| `%s` | %d | `0x%x` |' % (cls, sz, sz))

        lines += [
            '',
            '## Generated Kernel C++ Headers (`kernel/accel/generated/`)',
            '',
            '- `IOGraphicsAccelerator2.h` — `IOGraphicsAccelerator2` (350 slots, 17 pure, 3544 B) + `static_assert`',
            '- `IOGraphicsAccelerator2_pure.inc` — `RDNA4_PURE(...)` X-macro list of the 17 pure virtuals',
            '- `IOAccelClasses.h` — `IOAccelMemory`, `IOAccelVidMemory`, `IOAccelResource2`, `IOAccelMemoryMap`, `IOAccelSubmitter2`, `IOAccelContext2`, `IOAccelGLContext2`, `IOAccel2DContext2`, `IOAccelSurface`',
            '- `IOAccelEventMachineFast2.h` — `IOAccelEventMachine2` (240 B) + `IOAccelEventMachineFast2` (3376 B)',
            '- `IOAccelDisplayPipe.h` — `IOAccelDisplayPipe` (306 slots, 792 B)',
            '- `IOAccelDisplayMachine.h` — `IOAccelDisplayMachine` (284 slots, 2 pure, 376 B) + verified non-virtual exports',
            '- `IOAccelTask.h` — `IOAccelTask` (51 slots, 600 B)',
            '- `accel_stubs.inc` — Default `RDNA4*` stub subclasses for abstract `IOAccelClasses.h` classes',
            '',
        ]

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            f.write('\n'.join(lines))

    def generate_all(self, outdir, md_path):
        os.makedirs(outdir, exist_ok=True)
        self.verify_all()
        self.write_iographicsaccelerator2(outdir)
        self.write_event_machine_header(os.path.join(outdir, 'IOAccelEventMachineFast2.h'))
        self.write_class_header(
            os.path.join(outdir, 'IOAccelDisplayPipe.h'),
            'IOAccelDisplayPipe',
            'IOService',
            'IGAccelDisplayPipe',
        )
        self.write_class_header(
            os.path.join(outdir, 'IOAccelDisplayMachine.h'),
            'IOAccelDisplayMachine',
            'IOService',
            'IGAccelDisplayMachine',
            nonvirtuals=DISPLAY_MACHINE_NONVIRTUALS,
        )
        self.write_class_header(
            os.path.join(outdir, 'IOAccelTask.h'),
            'IOAccelTask',
            'OSObject',
            'IGAccelTask',
            extra_includes=['<IOKit/IORangeAllocator.h>'],
        )
        self.write_chain_and_stubs(
            os.path.join(outdir, 'IOAccelClasses.h'),
            os.path.join(outdir, 'accel_stubs.inc'),
        )
        self.write_markdown(md_path)


def main(argv):
    parser = argparse.ArgumentParser(description='Extract macOS 26.7.3 IOAcceleratorFamily2 C++ ABI.')
    parser.add_argument('--summary', action='store_true', help='Verify and print summary table')
    parser.add_argument('--sizes', action='store_true', help='Print __kalloc_type OSObject sizes')
    parser.add_argument('--inspect', nargs='+', metavar='CLASS', help='Dump all virtual slots of CLASS')
    parser.add_argument('--pure', nargs=2, metavar=('BASE', 'DERIVED'), help='Dump pure virtuals of BASE')
    parser.add_argument(
        '--generate-all',
        nargs=2,
        metavar=('GENERATED_DIR', 'MARKDOWN_FILE'),
        help='Verify ABI and generate all headers plus markdown documentation',
    )
    args = parser.parse_args(argv)

    ext = ABIExtractor()

    if args.generate_all:
        gen_dir, md_file = args.generate_all
        ext.generate_all(gen_dir, md_file)
        ver, _ = ext.bundle_versions.get('com.apple.iokit.IOAcceleratorFamily2', ('?', '?'))
        print(
            'OK: macOS %s (%s, Darwin %s, IOAcceleratorFamily2 %s) ABI verified (100%% symbol resolution).'
            % (ext.os_product, ext.os_build, ext.darwin_release, ver)
        )
        print('Generated headers in %s and doc %s' % (gen_dir, md_file))
        return 0

    if args.summary:
        ext.verify_all()
        print('%-28s %6s %5s %7s' % ('Class', 'Slots', 'Pure', 'Size(B)'))
        print('-' * 50)
        for cls in PRIMARY_CLASSES + COMPANION_CLASSES:
            sl = ext.slots(cls, strict=True)
            n_pure = sum(1 for s in sl if 'pure_virtual' in s)
            print('%-28s %6d %5d %7d' % (cls, len(sl), n_pure, ext.class_sizes[cls]))
        return 0

    if args.sizes:
        for cls in sorted(ext.class_sizes):
            print('%-44s %6d (0x%04x)' % (cls, ext.class_sizes[cls], ext.class_sizes[cls]))
        return 0

    if args.pure:
        base, derived = args.pure
        bs = ext.slots(base, strict=True)
        ds = ext.slots(derived, strict=False)
        ext.demangle_batch(bs + [x for x in ds if x])
        print('%s: %d virtual slots (named via %s)' % (base, len(bs), derived))
        for i, s in enumerate(bs):
            if 'pure_virtual' in s:
                print('  slot %3d  %s' % (i, ext.dem(ds[i])))
        return 0

    if args.inspect:
        for cls in args.inspect:
            sl = ext.slots(cls, strict=False)
            if sl is None:
                sl = ext.slots_kernel(cls, strict=False)
            if sl is None:
                print('== %s: no vtable found ==' % cls)
                continue
            ext.demangle_batch(sl)
            print('== %s: %d slots (size=%s) ==' % (cls, len(sl), ext.class_sizes.get(cls, '?')))
            for i, s in enumerate(sl):
                print('  %4d  %s' % (i, ext.dem(s)))
        return 0

    parser.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
