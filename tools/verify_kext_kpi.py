#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh contributors

"""Verify macOS 26.7.3 x86_64 kext KPI symbol resolution and Info.plist validity.

For each .kext bundle (or raw x86_64 Mach-O binary) passed on the command line:
  1. If a .kext bundle:
     - Parses Contents/Info.plist and validates CFBundleIdentifier,
       CFBundleExecutable, OSBundleLibraries, and IOKitPersonalities
       (IOPCIMatch / IOPCIPrimaryMatch / IOPCITunnelCompatible).
     - Verifies Contents/MacOS/<CFBundleExecutable> exists and is an x86_64 Mach-O.
     - Checks whether every OSBundleLibraries dependency is known in kernel/BootKC/
       SystemKC (or another kext passed on the command line).
     - Determines whether the kext is BootKC-only (OSBundleRequired in Root/Local-Root/
       Network-Root/Console/Safe Boot, or --bootkc, or declares no SystemKC libraries).
  2. Runs `nm -u` on the x86_64 Mach-O binary.
  3. Verifies EVERY undefined symbol exists in:
     - /System/Library/Kernels/kernel
     - /System/Library/KernelCollections/BootKernelExtensions.kc
     - /System/Library/KernelCollections/SystemKernelExtensions.kc
     - (and any sibling kexts passed on the command line if declared in OSBundleLibraries)
  4. Flags as an ERROR any BootKC-only kext that imports a symbol available ONLY in
     SystemKernelExtensions.kc (would fail to link into BootKC / early boot).

Exit status:
  0  iff all targets pass with 0 unresolved symbols, 0 BootKC violations, and valid plists.
  1  otherwise.
"""

import argparse
import os
import plistlib
import re
import subprocess
import sys

KERNEL_PATH = '/System/Library/Kernels/kernel'
BKC_PATH = '/System/Library/KernelCollections/BootKernelExtensions.kc'
KC_PATH = '/System/Library/KernelCollections/SystemKernelExtensions.kc'

BOOTKC_REQUIRED_VALUES = {
    'Root',
    'Local-Root',
    'Network-Root',
    'Console',
    'Safe Boot',
}


def run_cmd(*args):
    return subprocess.run(args, capture_output=True, text=True)


def load_defined_symbols(path):
    """Return (external_syms, local_syms) sets from an x86_64 Mach-O or kernel collection."""
    res = run_cmd('nm', '-arch', 'x86_64', path)
    if res.returncode != 0:
        res = run_cmd('nm', path)
    if res.returncode != 0:
        raise RuntimeError('nm failed on %s: %s' % (path, res.stderr.strip()))
    ext = set()
    loc = set()
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] != 'U':
            sym_type, sym_name = parts[1], parts[2]
            if sym_type.isupper():
                ext.add(sym_name)
            else:
                loc.add(sym_name)
    return ext, loc


def load_text_section_ranges(path):
    """Return list of (start_addr, end_addr) for (__TEXT,__text) sections from otool -l."""
    res = run_cmd('otool', '-l', '-arch', 'x86_64', path)
    if res.returncode != 0:
        res = run_cmd('otool', '-l', path)
    if res.returncode != 0:
        return []
    ranges = []
    cur_sect = None
    cur_seg = None
    cur_addr = None
    cur_size = None

    def flush():
        if cur_sect == '__text' and cur_seg == '__TEXT' and cur_addr is not None and cur_size is not None:
            if cur_size > 0:
                ranges.append((cur_addr, cur_addr + cur_size))

    for line in res.stdout.splitlines():
        s = line.strip()
        if s == 'Section':
            flush()
            cur_sect = None
            cur_seg = None
            cur_addr = None
            cur_size = None
        elif s.startswith('sectname '):
            cur_sect = s.split()[1]
        elif s.startswith('segname '):
            cur_seg = s.split()[1]
        elif s.startswith('addr '):
            try:
                cur_addr = int(s.split()[1], 0)
            except ValueError:
                cur_addr = None
        elif s.startswith('size '):
            try:
                cur_size = int(s.split()[1], 0)
            except ValueError:
                cur_size = None
    flush()
    return ranges


_RELOC_LINE_RE = re.compile(
    r'^([0-9a-fA-F]+)\s+(?:True|False)\s+(?:long|word|byte|\?\(\s*\d+\))\s+(True|False)\s+\S+\s+(?:True|False)\s+(\S+)$'
)


def load_text_reloc_symbols(path):
    """Return set of external symbol names referenced directly from (__TEXT,__text) relocations.

    Handles both MH_OBJECT (`Relocation information (...(__TEXT,__text))`) and
    linked MH_KEXT_BUNDLE (`External relocation information` filtered against
    `(__TEXT,__text)` [addr, addr + size) ranges from `otool -l`).
    """
    text_ranges = load_text_section_ranges(path)
    res = run_cmd('otool', '-rv', '-arch', 'x86_64', path)
    if res.returncode != 0:
        res = run_cmd('otool', '-rv', path)
    if res.returncode != 0:
        # Returning an empty set here would silently turn the "direct __TEXT reference to a
        # non-exported KC symbol" check into a no-op. Fail loudly instead.
        raise RuntimeError('otool -rv failed on %s: %s' % (path, res.stderr.strip()))
    mode = None  # 'text_section' | 'ext_reloc' | None
    syms = set()
    for line in res.stdout.splitlines():
        s = line.strip()
        if s.startswith('Relocation information ('):
            mode = 'text_section' if '(__TEXT,__text)' in s else None
            continue
        if s.startswith('External relocation information'):
            mode = 'ext_reloc'
            continue
        if s.startswith('Local relocation information'):
            mode = None
            continue
        if mode is None or not s or s.startswith('address'):
            continue
        m = _RELOC_LINE_RE.match(s)
        if not m:
            continue
        addr_hex, is_extern, sym_name = m.groups()
        if is_extern != 'True':
            continue
        if mode == 'text_section':
            syms.add(sym_name)
        elif mode == 'ext_reloc':
            addr = int(addr_hex, 16)
            for start, end in text_ranges:
                if start <= addr < end:
                    syms.add(sym_name)
                    break
    return syms


def load_undefined_symbols(path):
    res = run_cmd('nm', '-u', '-arch', 'x86_64', path)
    if res.returncode != 0:
        res = run_cmd('nm', '-u', path)
    if res.returncode != 0:
        raise RuntimeError('nm -u failed on %s: %s' % (path, res.stderr.strip()))
    undef = []
    for line in res.stdout.splitlines():
        s = line.strip()
        if not s or s.endswith(':'):
            continue
        # Handle both `                 U _foo` and `_foo`
        parts = s.split()
        sym = parts[-1]
        undef.append(sym)
    return sorted(set(undef))


def check_x86_64_macho(path):
    res = run_cmd('otool', '-hv', '-arch', 'x86_64', path)
    if res.returncode != 0 or 'X86_64' not in res.stdout:
        res2 = run_cmd('otool', '-hv', path)
        if res2.returncode != 0 or 'X86_64' not in res2.stdout:
            return False, (res.stderr or res2.stderr or res2.stdout).strip()
        return True, res2.stdout
    return True, res.stdout


def load_prelink_bundles(kc_path):
    out = run_cmd('otool', '-l', kc_path).stdout
    bundles = {}
    cur = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith('segname'):
            cur = {'name': s.split()[1]}
        elif cur is not None and s.startswith('fileoff'):
            cur['fo'] = int(s.split()[1])
        elif cur is not None and s.startswith('filesize'):
            cur['fs'] = int(s.split()[1])
            if cur['name'] == '__PRELINK_INFO' and cur['fs']:
                with open(kc_path, 'rb') as f:
                    f.seek(cur['fo'])
                    raw = f.read(cur['fs'])
                end = raw.find(b'</plist>')
                if end != -1:
                    pl = plistlib.loads(raw[:end + 8])
                    for it in pl.get('_PrelinkInfoDictionary', []):
                        bid = it.get('CFBundleIdentifier')
                        if bid:
                            bundles[bid] = it.get('CFBundleVersion', '?')
            cur = None
    return bundles


class SystemKPI:
    def __init__(self, kernel_path=KERNEL_PATH, bkc_path=BKC_PATH, kc_path=KC_PATH):
        self.kernel_ext, self.kernel_loc = load_defined_symbols(kernel_path)
        self.bkc_ext, self.bkc_loc = load_defined_symbols(bkc_path)
        self.kc_ext, self.kc_loc = load_defined_symbols(kc_path)
        self.bkc_bundles = load_prelink_bundles(bkc_path)
        self.kc_bundles = load_prelink_bundles(kc_path)

    def classify_symbol(self, sym):
        """Return (location, visibility) where location is kernel/BootKC/SystemKC/None
        and visibility is 'external' or 'local'."""
        if sym in self.kernel_ext:
            return 'kernel', 'external'
        if sym in self.bkc_ext:
            return 'BootKC', 'external'
        if sym in self.kc_ext:
            return 'SystemKC', 'external'
        if sym in self.kernel_loc:
            return 'kernel', 'local'
        if sym in self.bkc_loc:
            return 'BootKC', 'local'
        if sym in self.kc_loc:
            return 'SystemKC', 'local'
        return None, None


def inspect_kext_bundle(kext_path):
    errors = []
    warnings = []
    info = {
        'bundle_id': None,
        'executable': None,
        'exec_path': None,
        'libraries': {},
        'os_bundle_required': None,
        'personalities': [],
    }
    plist_path = os.path.join(kext_path, 'Contents', 'Info.plist')
    if not os.path.isfile(plist_path):
        errors.append('Missing Contents/Info.plist')
        return info, errors, warnings

    try:
        with open(plist_path, 'rb') as f:
            pl = plistlib.load(f)
    except Exception as exc:
        errors.append('Failed to parse Contents/Info.plist: %s' % exc)
        return info, errors, warnings

    if not isinstance(pl, dict):
        errors.append('Info.plist root is not a dictionary')
        return info, errors, warnings

    bid = pl.get('CFBundleIdentifier')
    if not isinstance(bid, str) or not bid.strip():
        errors.append('Missing or invalid CFBundleIdentifier')
    else:
        info['bundle_id'] = bid

    exe = pl.get('CFBundleExecutable')
    if exe is not None:
        if not isinstance(exe, str) or not exe.strip():
            errors.append('Invalid CFBundleExecutable')
        else:
            info['executable'] = exe
            exec_path = os.path.join(kext_path, 'Contents', 'MacOS', exe)
            if not os.path.isfile(exec_path):
                errors.append('CFBundleExecutable binary not found: %s' % exec_path)
            else:
                info['exec_path'] = exec_path
    else:
        warnings.append('No CFBundleExecutable (codeless kext)')

    libs = pl.get('OSBundleLibraries')
    if libs is None:
        if info['exec_path']:
            errors.append('Executable kext missing OSBundleLibraries')
    elif not isinstance(libs, dict):
        errors.append('OSBundleLibraries is not a dictionary')
    else:
        info['libraries'] = libs
        for dep, ver in libs.items():
            if not isinstance(ver, str) or not ver.strip():
                errors.append('Invalid version for OSBundleLibraries[%s]: %r' % (dep, ver))

    req = pl.get('OSBundleRequired')
    if req is not None:
        if not isinstance(req, str):
            errors.append('Invalid OSBundleRequired: %r' % (req,))
        else:
            info['os_bundle_required'] = req

    pers = pl.get('IOKitPersonalities')
    if pers is not None:
        if not isinstance(pers, dict):
            errors.append('IOKitPersonalities is not a dictionary')
        else:
            for pname, pdict in pers.items():
                if not isinstance(pdict, dict):
                    errors.append('IOKitPersonalities.%s is not a dictionary' % pname)
                    continue
                pci_match = pdict.get('IOPCIMatch') or pdict.get('IOPCIPrimaryMatch')
                tunnel = pdict.get('IOPCITunnelCompatible')
                if tunnel is not None and not isinstance(tunnel, bool):
                    errors.append(
                        'IOKitPersonalities.%s: IOPCITunnelCompatible must be boolean, got %r'
                        % (pname, tunnel)
                    )
                if pci_match is not None and not isinstance(pci_match, str):
                    errors.append(
                        'IOKitPersonalities.%s: IOPCIMatch/IOPCIPrimaryMatch must be string, got %r'
                        % (pname, pci_match)
                    )
                info['personalities'].append({
                    'name': pname,
                    'provider': pdict.get('IOProviderClass'),
                    'class': pdict.get('IOClass'),
                    'pci_match': pci_match,
                    'tunnel_compatible': tunnel,
                })

    return info, errors, warnings


def verify_target(path, kpi, sibling_exports, force_bootkc=False, verbose=False):
    errors = []
    warnings = []
    is_bundle = os.path.isdir(path) and (
        path.rstrip('/').endswith('.kext') or os.path.isfile(os.path.join(path, 'Contents', 'Info.plist'))
    )

    info = None
    if is_bundle:
        info, perrs, pwarns = inspect_kext_bundle(path)
        errors.extend(perrs)
        warnings.extend(pwarns)
        bin_path = info['exec_path']
    else:
        if not os.path.isfile(path):
            errors.append('Path does not exist: %s' % path)
            return False, errors, warnings, {}
        bin_path = path

    # Validate OSBundleLibraries & determine BootKC-only status
    bootkc_only = force_bootkc
    declares_systemkc_lib = False
    allowed_siblings = set()

    if info is not None:
        if info['os_bundle_required'] in BOOTKC_REQUIRED_VALUES:
            bootkc_only = True
        for dep in info['libraries']:
            if dep in kpi.kc_bundles:
                declares_systemkc_lib = True
            elif dep in kpi.bkc_bundles or dep.startswith('com.apple.kpi.') or dep.startswith('com.apple.kernel'):
                pass
            elif dep in sibling_exports:
                allowed_siblings.add(dep)
            else:
                errors.append('OSBundleLibraries dependency not found in kernel/BootKC/SystemKC: %s' % dep)

        if info['libraries'] and not declares_systemkc_lib and not allowed_siblings:
            # Every declared dependency lives in kernel/BootKC
            bootkc_only = True

        if bootkc_only and declares_systemkc_lib and info['os_bundle_required'] in BOOTKC_REQUIRED_VALUES:
            errors.append(
                'BootKC kext (OSBundleRequired=%s) declares SystemKC library dependency'
                % info['os_bundle_required']
            )

    stats = {
        'kernel': 0,
        'BootKC': 0,
        'SystemKC': 0,
        'vtable_local': 0,
        'sibling': 0,
        'unresolved': 0,
        'bootkc_only': bootkc_only,
    }

    if bin_path is None:
        return len(errors) == 0, errors, warnings, stats

    ok_macho, macho_info = check_x86_64_macho(bin_path)
    if not ok_macho:
        errors.append('Not a valid x86_64 Mach-O binary: %s (%s)' % (bin_path, macho_info))
        return False, errors, warnings, stats

    undef = load_undefined_symbols(bin_path)
    text_refs = load_text_reloc_symbols(bin_path)
    unresolved = []
    non_exported_code_refs = []
    systemkc_only_syms = []

    for sym in undef:
        loc, vis = kpi.classify_symbol(sym)
        if loc is not None:
            if vis == 'external':
                stats[loc] += 1
            else:
                # Non-external symbol in KC (e.g. inline superclass virtual patched by kxld_vtable_patch):
                # valid ONLY if not directly called/referenced from (__TEXT,__text).
                if sym in text_refs:
                    non_exported_code_refs.append((sym, loc))
                    stats['unresolved'] += 1
                else:
                    stats['vtable_local'] += 1
                    stats[loc] += 1
            if loc == 'SystemKC':
                systemkc_only_syms.append(sym)
        else:
            found_sib = False
            for dep in allowed_siblings:
                if sym in sibling_exports[dep]:
                    stats['sibling'] += 1
                    found_sib = True
                    break
            if not found_sib:
                stats['unresolved'] += 1
                unresolved.append(sym)

    if unresolved:
        errors.append('%d unresolved undefined symbol(s):' % len(unresolved))
        for s in unresolved[:50]:
            errors.append('  UNRESOLVED: %s' % s)
        if len(unresolved) > 50:
            errors.append('  ... and %d more' % (len(unresolved) - 50))

    if non_exported_code_refs:
        errors.append(
            '%d direct __TEXT reference(s) to non-exported (local) KC symbol(s):'
            % len(non_exported_code_refs)
        )
        for s, loc in non_exported_code_refs[:50]:
            errors.append('  NON_EXPORTED_CALL (%s): %s' % (loc, s))

    if bootkc_only and systemkc_only_syms:
        errors.append(
            'BootKC-only kext imports %d symbol(s) available ONLY in SystemKernelExtensions.kc:'
            % len(systemkc_only_syms)
        )
        for s in systemkc_only_syms[:50]:
            errors.append('  SYSTEMKC_ONLY: %s' % s)
        if len(systemkc_only_syms) > 50:
            errors.append('  ... and %d more' % (len(systemkc_only_syms) - 50))

    if verbose and info:
        print('  Bundle ID:         %s' % info['bundle_id'])
        print('  Executable:        %s' % info['executable'])
        print('  OSBundleRequired:  %s' % info['os_bundle_required'])
        print('  OSBundleLibraries: %s' % ', '.join(sorted(info['libraries'].keys())))
        for p in info['personalities']:
            print(
                '  Personality %-28s class=%s provider=%s IOPCIMatch=%s IOPCITunnelCompatible=%s'
                % (p['name'], p['class'], p['provider'], p['pci_match'], p['tunnel_compatible'])
            )

    return len(errors) == 0, errors, warnings, stats


def main(argv):
    parser = argparse.ArgumentParser(
        description='Verify x86_64 kext bundles / Mach-O binaries against macOS kernel/BootKC/SystemKC KPIs.'
    )
    parser.add_argument('targets', nargs='+', help='One or more .kext bundles or Mach-O binaries')
    parser.add_argument('--bootkc', action='store_true', help='Enforce BootKC-only symbol rules on all targets')
    parser.add_argument('-v', '--verbose', action='store_true', help='Print plist details')
    args = parser.parse_args(argv)

    kpi = SystemKPI()
    print(
        'Loaded system KPIs: kernel=%d ext (+%d loc), BootKC=%d ext (+%d loc, %d bundles), SystemKC=%d ext (+%d loc, %d bundles)'
        % (
            len(kpi.kernel_ext),
            len(kpi.kernel_loc),
            len(kpi.bkc_ext),
            len(kpi.bkc_loc),
            len(kpi.bkc_bundles),
            len(kpi.kc_ext),
            len(kpi.kc_loc),
            len(kpi.kc_bundles),
        )
    )

    # Pre-scan any sibling .kext bundles passed on the CLI so multi-kext stacks resolve cleanly
    sibling_exports = {}
    for t in args.targets:
        if os.path.isdir(t) and os.path.isfile(os.path.join(t, 'Contents', 'Info.plist')):
            info, perrs, _ = inspect_kext_bundle(t)
            if not perrs and info['bundle_id'] and info['exec_path']:
                try:
                    sibling_exports[info['bundle_id']], _ = load_defined_symbols(info['exec_path'])
                except Exception:
                    pass

    all_ok = True
    for t in args.targets:
        print('\n=== Verifying: %s ===' % t)
        ok, errs, warns, stats = verify_target(
            t, kpi, sibling_exports, force_bootkc=args.bootkc, verbose=args.verbose
        )
        for w in warns:
            print('  WARN: %s' % w)
        for e in errs:
            print('  ERROR: %s' % e)
        if stats:
            print(
                '  Symbols: kernel=%d BootKC=%d SystemKC=%d (vtable_patched=%d) sibling=%d unresolved=%d (bootkc_only=%s)'
                % (
                    stats['kernel'],
                    stats['BootKC'],
                    stats['SystemKC'],
                    stats['vtable_local'],
                    stats['sibling'],
                    stats['unresolved'],
                    stats['bootkc_only'],
                )
            )
        print('  Result: %s' % ('PASS' if ok else 'FAIL'))
        if not ok:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
