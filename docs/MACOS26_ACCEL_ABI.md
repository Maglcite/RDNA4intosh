# macOS 26.7.3 (Darwin 25.6.0) IOAcceleratorFamily2 Kernel ABI

Generated cleanly by `tools/extract_macos26_abi.py` directly from this host machine's read-only system binaries:
- `/System/Library/Kernels/kernel`
- `/System/Library/KernelCollections/BootKernelExtensions.kc`
- `/System/Library/KernelCollections/SystemKernelExtensions.kc`

**Methodology (zero disassembly):** Uses only `otool -l` Mach-O load commands, `nm -n -arch x86_64` symbol tables, raw vtable pointer words decoded via `DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE`, `__PRELINK_INFO` plists, and `__DATA_CONST,__kalloc_type` (`kalloc_type_view`) object-size records. No executable code was disassembled or decompiled.

## Host Environment & Bundle Versions

| Component | macOS 26.7.3 (This Host) | macOS 15.7.3 / 15.8.2 Baseline |
|---|---|---|
| macOS Version | `26.7.3` (Build `25G342`) | `15.7.3` / `15.8.2` |
| Darwin Kernel | `25.6.0` (x86_64) | `24.6.0` (x86_64) |
| `com.apple.iokit.IOAcceleratorFamily2` | `487.4.4` (`487.4.4`) | `485` |
| `com.apple.iokit.IOGraphicsFamily` | `600` | `598` / `599` |
| `com.apple.kext.AMDRadeonX6000` | `7.0.1` (`7.1.8`) | `6.x` |

## Chained-Fixup Verification (`DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE`)

- `BootKernelExtensions.kc` lowest mapped segment VM address: `0xffffff8000100000`
- Derived `/System/Library/Kernels/kernel` offset base: `0xffffff8000018000`
- Cross-check on raw vtable word 4 (virtual slot 2): `IOGraphicsAccelerator2` decodes `cacheLevel = 0` -> `__ZNK8OSObject7releaseEi`, matching both `BootKernelExtensions.kc` and `/System/Library/Kernels/kernel` `IOService` slot 4 identically.
- **Symbol resolution:** **100% (0 unresolved slots)** across all 4 SDK base classes (`OSObject`, `IORegistryEntry`, `IOService`, `IOUserClient`) and all 25 extracted `IOAccelerator` / `IOGraphicsAccelerator2` / `IOAccel*` classes.
- **Pure virtual cross-check:** Every pure virtual slot on `IOGraphicsAccelerator2`, `IOAccelSurface`, `IOAccelResource2`, `IOAccelEventMachineFast2`, and `IOAccelDisplayMachine` was verified to have identical method names, parameter types, and `const` qualifiers in both Intel (`IntelAccelerator` / `IGAccel*`) and AMD (`AMDRadeonX6000_*`) shipped drivers.

## SDK Base Class Verification

| Class | Virtual Slots | `sizeof` (bytes) | Source |
|---|---:|---:|---|
| `OSObject` | 35 | 16 | `kernel` + `MacOSX26.5.sdk` |
| `IORegistryEntry` | 127 | 40 | `kernel` + `MacOSX26.5.sdk` |
| `IOService` | 266 | 136 | `kernel` + `MacOSX26.5.sdk` |
| `IOUserClient` | 300 | 216 | `kernel` + `MacOSX26.5.sdk` |
| `IOAccelerator` | 266 | 136 | `SystemKC` + `MacOSX26.5.sdk` |

## Target Class Summary (macOS 26.7.3 vs macOS 15)

Object sizes below are extracted directly from `__DATA_CONST,__kalloc_type` (`flags == 0x61`, `OSObject` allocation views) and verified against `len(kt_signature) * 8 == kt_size`.

| Class | Slots (26.7.3) | Pure Virtuals | Size (bytes) | macOS 15 (485) | Delta |
|---|---:|---:|---:|---|---|
| `IOGraphicsAccelerator2` | 350 | 17 | 3544 | 350 slots, 17 pure, 3544 B | Identical |
| `IOAccelDevice2` | 309 | 0 | 392 | 309 slots, 0 pure, 392 B | Identical |
| `IOAccelSharedUserClient2` | 308 | 0 | 360 | 308 slots, 0 pure, 360 B | Identical |
| `IOAccelCommandQueue` | 337 | 0 | 1704 | 337 slots, 0 pure, 1704 B | Identical |
| `IOAccelSurface` | 327 | 5 | 4920 | 327 slots, 5 pure, 4920 B | Identical |
| `IOAccel2DContext2` | 368 | 2 | 4352 | 368 slots, 2 pure, 4352 B | Identical |
| `IOAccelDisplayPipe` | 306 | 0 | 792 | 306 slots, 0 pure, 792 B | Identical |
| `IOAccelContext2` | 360 | 0 | 4264 | 360 slots, 0 pure, 4264 B | Identical |
| `IOAccelResource2` | 79 | 7 | 384 | 79 slots, 7 pure, 384 B | Identical |
| `IOAccelShared2` | 45 | 0 | 312 | 45 slots, 0 pure, 312 B | Identical |
| `IOAccelChannel2` | 52 | 3 | 112 | 52 slots, 3 pure, 112 B | Identical |
| `IOAccelMemory` | 60 | 11 | 176 | 60 slots, 11 pure, 176 B | Identical |
| `IOAccelEventMachine2` | 84 | 34 | 240 | 84 slots, 34 pure, 240 B | Identical |
| `IOAccelEventMachineFast2` | 95 | 4 | 3376 | 95 slots, 4 pure, 3376 B | Identical |
| `IOAccelSubmitter2` | 316 | 5 | 1384 | 316 slots, 5 pure, 1384 B | Identical |
| `IOAccelDisplayMachine` | 284 | 2 | 376 | 284 slots, 2 pure, 376 B | Identical |
| `IOAccelTask` | 51 | 0 | 600 | 51 slots, 0 pure, 600 B | Identical |
| `IOAccelerator` | 266 | 0 | 136 | 266 slots, 0 pure, 136 B | Identical |
| `IOAccelSysMemory` | 66 | 0 | 408 | 66 slots, 0 pure, 408 B | Identical |
| `IOAccelVidMemory` | 69 | 3 | 272 | 69 slots, 3 pure, 272 B | Identical |
| `IOAccelMemoryMap` | 57 | 3 | 280 | 57 slots, 3 pure, 280 B | Identical |
| `IOAccelGLContext2` | 373 | 4 | 4664 | 373 slots, 4 pure, 4664 B | Identical |
| `IOAccelCLContext2` | 366 | 0 | 4328 | 366 slots, 0 pure, 4328 B | Identical |
| `IOAccelVideoContext2` | 366 | 0 | 4328 | 366 slots, 0 pure, 4328 B | Identical |
| `IOAccelFIFOChannel2` | 66 | 3 | 232 | 66 slots, 3 pure, 232 B | Identical |

### ABI Compatibility Finding (macOS 26.7.3 vs macOS 15)

All 25 extracted `IOAcceleratorFamily2` / `IOGraphicsFamily` classes have **identical vtable slot counts, pure virtual slot indices, method signatures, and object byte sizes** between macOS 15 (`IOAcceleratorFamily2 485`) and macOS 26.7.3 (`IOAcceleratorFamily2 487.4.4`).

## `IOGraphicsAccelerator2` Own Virtuals (Slots 266..349; 17 Pure Virtual)

| Slot | Offset | Method | Pure |
|---:|---:|---|---|
| 266 | +0 | `IOGraphicsAccelerator2::acceleratorDidLock(char const*, int)` |  |
| 267 | +1 | `IOGraphicsAccelerator2::acceleratorWillUnlock(char const*, int)` |  |
| 268 | +2 | `IOGraphicsAccelerator2::tmpTotalVRAM()` |  |
| 269 | +3 | `IOGraphicsAccelerator2::totalTextureMemory()` |  |
| 270 | +4 | `IOGraphicsAccelerator2::isIdle()` |  |
| 271 | +5 | `IntelAccelerator::getStampMemory(unsigned int*)` | **pure** |
| 272 | +6 | `IOGraphicsAccelerator2::createEventMachine()` |  |
| 273 | +7 | `IntelAccelerator::newEventMachine()` | **pure** |
| 274 | +8 | `IOGraphicsAccelerator2::newClientSharedRO()` |  |
| 275 | +9 | `IOGraphicsAccelerator2::newClientSharedRW()` |  |
| 276 | +10 | `IOGraphicsAccelerator2::deleteClientSharedRO(IOAccelClientSharedRO*)` |  |
| 277 | +11 | `IOGraphicsAccelerator2::deleteClientSharedRW(IOAccelClientSharedRW*)` |  |
| 278 | +12 | `IOGraphicsAccelerator2::createShared(task*)` |  |
| 279 | +13 | `IOGraphicsAccelerator2::createSysMemory()` |  |
| 280 | +14 | `IOGraphicsAccelerator2::createVidMemory(IOAccelShared2*, IOAccelResource2*, unsigned long long, void*)` |  |
| 281 | +15 | `IOGraphicsAccelerator2::createMemoryMap(IOAccelTask*, IOAccelMemory*, unsigned int)` |  |
| 282 | +16 | `IOGraphicsAccelerator2::createResource(IOAccelShared2*, unsigned int)` |  |
| 283 | +17 | `IOGraphicsAccelerator2::createCommandDescriptor()` |  |
| 284 | +18 | `IOGraphicsAccelerator2::deleteCommandDescriptor(IOAccelCommandDescriptor*)` |  |
| 285 | +19 | `IOGraphicsAccelerator2::newBlockFence()` |  |
| 286 | +20 | `IOGraphicsAccelerator2::scrubEvents()` |  |
| 287 | +21 | `IOGraphicsAccelerator2::createDrawable(IOAccelSurface*, IOAccelShared2*, bool)` |  |
| 288 | +22 | `IOGraphicsAccelerator2::resourceTypeForIOSurface(IOSurface*)` |  |
| 289 | +23 | `IOGraphicsAccelerator2::createDisplayPipe(IOFramebuffer*, unsigned int)` |  |
| 290 | +24 | `IOGraphicsAccelerator2::createMemoryDescriptorWithAddressRange(unsigned long long, unsigned long long, unsigned int, task*)` |  |
| 291 | +25 | `IOGraphicsAccelerator2::createMemoryDescriptorWithPersistentMemoryDescriptor(IOMemoryDescriptor*)` |  |
| 292 | +26 | `IOGraphicsAccelerator2::createBufferMemoryDescriptorWithOptions(unsigned int, unsigned long, unsigned long)` |  |
| 293 | +27 | `IOGraphicsAccelerator2::createBufferMemoryDescriptorInTaskWithOptions(task*, unsigned int, unsigned long, unsigned long)` |  |
| 294 | +28 | `IOGraphicsAccelerator2::freeAllGPUMappings()` |  |
| 295 | +29 | `IOGraphicsAccelerator2::freeWaitToPrepareVidMemory(IOAccelVidMemory*, bool, bool)` |  |
| 296 | +30 | `IOGraphicsAccelerator2::freeWaitToPrepareVidMap(IOAccelMemoryMap*, bool, bool)` |  |
| 297 | +31 | `IOGraphicsAccelerator2::unwireAllVidMemory()` |  |
| 298 | +32 | `IOGraphicsAccelerator2::freeAllVidMemoryMappings()` |  |
| 299 | +33 | `IOGraphicsAccelerator2::pageoffSurfaceInLinear()` |  |
| 300 | +34 | `IOGraphicsAccelerator2::freeWaitToPrepareSysMemory(IOAccelSysMemory*, bool)` |  |
| 301 | +35 | `IOGraphicsAccelerator2::freeWaitToPrepareSysMap(IOAccelMemoryMap*, bool)` |  |
| 302 | +36 | `IOGraphicsAccelerator2::collectGartWirings()` |  |
| 303 | +37 | `IOGraphicsAccelerator2::unwireAllSysMemory()` |  |
| 304 | +38 | `IOGraphicsAccelerator2::freeAllSysMemoryMappings()` |  |
| 305 | +39 | `IOGraphicsAccelerator2::getMaxSingleSysMemorySize()` |  |
| 306 | +40 | `IOGraphicsAccelerator2::getMaxWiredSysMemorySize()` |  |
| 307 | +41 | `IntelAccelerator::createUserGPUTask()` | **pure** |
| 308 | +42 | `IOGraphicsAccelerator2::acceleratorFinalize()` |  |
| 309 | +43 | `IOGraphicsAccelerator2::submitSwapCopy(IOAccelEvent*, IOAccelResource2*, IOAccelResource2*)` |  |
| 310 | +44 | `IntelAccelerator::populateAccelConfig(IOAccelConfig*)` | **pure** |
| 311 | +45 | `IOGraphicsAccelerator2::calcMaxGPUPhysicalMemoryBytes(unsigned long long)` |  |
| 312 | +46 | `IntelAccelerator::configureDevice(IOPCIDevice*)` | **pure** |
| 313 | +47 | `IntelAccelerator::teardownDevice(IOPCIDevice*)` | **pure** |
| 314 | +48 | `IntelAccelerator::createKernelGPUTask()` | **pure** |
| 315 | +49 | `IOGraphicsAccelerator2::systemWillSleep()` |  |
| 316 | +50 | `IOGraphicsAccelerator2::systemDidWake()` |  |
| 317 | +51 | `IOGraphicsAccelerator2::systemWillChangeSpeed()` |  |
| 318 | +52 | `IOGraphicsAccelerator2::systemDidChangeSpeed()` |  |
| 319 | +53 | `IOGraphicsAccelerator2::configIsHeadless()` |  |
| 320 | +54 | `IntelAccelerator::newDisplayMachine()` | **pure** |
| 321 | +55 | `IOGraphicsAccelerator2::newShared()` |  |
| 322 | +56 | `IOGraphicsAccelerator2::newSharedUserClient()` |  |
| 323 | +57 | `IOGraphicsAccelerator2::newDevice()` |  |
| 324 | +58 | `IntelAccelerator::newGLContext()` | **pure** |
| 325 | +59 | `IntelAccelerator::newCLContext()` | **pure** |
| 326 | +60 | `IntelAccelerator::newSurface()` | **pure** |
| 327 | +61 | `IntelAccelerator::new2DContext()` | **pure** |
| 328 | +62 | `IntelAccelerator::newVideoContext()` | **pure** |
| 329 | +63 | `IOGraphicsAccelerator2::newDisplayPipe()` |  |
| 330 | +64 | `IOGraphicsAccelerator2::newDrawable()` |  |
| 331 | +65 | `IOGraphicsAccelerator2::newContext(unsigned int)` |  |
| 332 | +66 | `IntelAccelerator::newSysMemory()` | **pure** |
| 333 | +67 | `IntelAccelerator::newVidMemory()` | **pure** |
| 334 | +68 | `IntelAccelerator::newResource()` | **pure** |
| 335 | +69 | `IOGraphicsAccelerator2::newCommandDescriptor()` |  |
| 336 | +70 | `IOGraphicsAccelerator2::newStatistics()` |  |
| 337 | +71 | `IntelAccelerator::newMemoryMap()` | **pure** |
| 338 | +72 | `IOGraphicsAccelerator2::getMaxResourceSize()` |  |
| 339 | +73 | `IOGraphicsAccelerator2::newRemoteMemory()` |  |
| 340 | +74 | `IOGraphicsAccelerator2::createRemoteMemory(IOAccelShared2*, unsigned long long, unsigned int, unsigned int)` |  |
| 341 | +75 | `IOGraphicsAccelerator2::newContextEventFence()` |  |
| 342 | +76 | `IOGraphicsAccelerator2::createIODMACommand()` |  |
| 343 | +77 | `IOGraphicsAccelerator2::triage(char**, unsigned long long*)` |  |
| 344 | +78 | `IOGraphicsAccelerator2::_RESERVEDIOGraphicsAccelerator3()` |  |
| 345 | +79 | `IOGraphicsAccelerator2::_RESERVEDIOGraphicsAccelerator4()` |  |
| 346 | +80 | `IOGraphicsAccelerator2::_RESERVEDIOGraphicsAccelerator5()` |  |
| 347 | +81 | `IOGraphicsAccelerator2::describeDriverAllocations(IOAccelAllocationInfo*)` |  |
| 348 | +82 | `IOGraphicsAccelerator2::newCommandQueue()` |  |
| 349 | +83 | `IOGraphicsAccelerator2::ktraceStateChanged()` |  |

## `IOAccelSurface`: Pure Virtual Slots (Named via `IGAccelSurface`)

| Slot | Method |
|---:|---|
| 300 | `IGAccelSurface::copyFromBuffer(int, int, int, int, unsigned int, unsigned int, IOAccelEvent*, IOAccelResource2*, IOAccelSysMemory*, unsigned int, unsigned long long, unsigned int)` |
| 301 | `IGAccelSurface::copyToBuffer(int, int, int, int, unsigned int, unsigned int, IOAccelEvent*, IOAccelResource2*, IOAccelSysMemory*, unsigned int, unsigned long long, unsigned int)` |
| 302 | `IGAccelSurface::submitSwapCopy(IOAccelEvent*, IOAccelResource2*, IOAccelResource2*)` |
| 306 | `IGAccelSurface::shapeSurface(unsigned int, unsigned short, unsigned short)` |
| 307 | `IGAccelSurface::getDirtyBufferBitsFromPrivateModeBits(unsigned long long)` |

## `IOAccel2DContext2`: Pure Virtual Slots (Named via `IGAccel2DContext`)

| Slot | Method |
|---:|---|
| 360 | `IGAccel2DContext::blitCopy(IOAccelEvent*, IOAccelResource2*, IOAccelResource2*, IOAccel2DBlitRectStruc*, unsigned int)` |
| 361 | `IGAccel2DContext::blitFill(IOAccelEvent*, unsigned int, IOAccelResource2*, IOAccel2DBlitRectStruc*, unsigned int)` |

## `IOAccelGLContext2`: Pure Virtual Slots (Named via `IGAccelGLContext`)

| Slot | Method |
|---:|---|
| 360 | `IGAccelGLContext::addDrawableToChannel(IOAccelDrawable2*)` |
| 361 | `IGAccelGLContext::removeDrawableFromChannel(IOAccelDrawable2*)` |
| 362 | `IGAccelGLContext::setCompatibleSurfaceMode(unsigned long long*, unsigned long long, int)` |
| 365 | `IGAccelGLContext::get_temp_allocation_info(IOAccelDrawable2*, unsigned int*, unsigned int*)` |

## `IOAccelResource2`: Pure Virtual Slots (Named via `IGAccelResource`)

| Slot | Method |
|---:|---|
| 58 | `IGAccelResource::rebuildPagingBuffer()` |
| 60 | `IGAccelResource::getLevelOffset(unsigned char, unsigned char, int*)` |
| 61 | `IGAccelResource::getBackingLevelOffset(unsigned char, unsigned char, int*)` |
| 62 | `IGAccelResource::calculateIOSurfaceDeviceCacheVRAMBytes(unsigned long long*, unsigned long long*)` |
| 63 | `IGAccelResource::addToAperture()` |
| 64 | `IGAccelResource::removeFromAperture()` |
| 65 | `IGAccelResource::getApertureMemoryDescriptor(unsigned long long*)` |

## `IOAccelMemory`: Pure Virtual Slots (Named via `IOAccelSysMemory`)

| Slot | Method |
|---:|---|
| 37 | `IOAccelSysMemory::getDirtySize() const` |
| 38 | `IOAccelSysMemory::getResidentSize() const` |
| 43 | `IOAccelSysMemory::getPhysicalSegment(unsigned long long, unsigned long long*)` |
| 44 | `IOAccelSysMemory::setPurgeable(unsigned int, unsigned int*)` |
| 45 | `IOAccelSysMemory::setTag(unsigned int)` |
| 46 | `IOAccelSysMemory::getTag()` |
| 47 | `IOAccelSysMemory::matchForReuse(void*, unsigned long long)` |
| 54 | `IOAccelSysMemory::wire()` |
| 55 | `IOAccelSysMemory::unwire()` |
| 58 | `IOAccelSysMemory::increment_wire_count()` |
| 59 | `IOAccelSysMemory::decrement_wire_count()` |

## `IOAccelVidMemory`: Pure Virtual Slots (Named via `AMDRadeonX6000_AMDAccelVidMemory`)

| Slot | Method |
|---:|---|
| 43 | `AMDRadeonX6000_AMDAccelVidMemory::getPhysicalSegment(unsigned long long, unsigned long long*)` |
| 61 | `AMDRadeonX6000_AMDAccelVidMemory::allocPhysical()` |
| 62 | `AMDRadeonX6000_AMDAccelVidMemory::deallocPhysical()` |

## `IOAccelMemoryMap`: Pure Virtual Slots (Named via `IGAccelMemoryMap`)

| Slot | Method |
|---:|---|
| 46 | `IGAccelMemoryMap::commitIntoGPUPageTable()` |
| 47 | `IGAccelMemoryMap::releaseFromGPUPageTable()` |
| 48 | `IGAccelMemoryMap::updateGPUPageTable()` |

## `IOAccelChannel2`: Pure Virtual Slots (Named via `AMDRadeonX6000_AMDAccelChannel`)

| Slot | Method |
|---:|---|
| 36 | `IOAccelFIFOChannel2::getFirstPendingEvent()` |
| 38 | `AMDRadeonX6000_AMDAccelChannel::submitCommands(IOAccelCommandDescriptor*)` |
| 44 | `IOAccelFIFOChannel2::restart()` |

## `IOAccelSubmitter2`: Pure Virtual Slots (Named via `IGAccelGLContext`)

| Slot | Method |
|---:|---|
| 300 | `IOAccelContext2::getOwningTask() const` |
| 301 | `IOAccelContext2::getGPUTask() const` |
| 302 | `IOAccelContext2::getOwningTaskPid() const` |
| 303 | `IOAccelContext2::affectedByHardwareReset(bool, unsigned int)` |
| 305 | `IOAccelContext2::shouldHardwareCommandNooped()` |

## `IOAccelDisplayMachine`: Pure Virtual Slots (Named via `IGAccelDisplayMachine`)

| Slot | Method |
|---:|---|
| 269 | `IGAccelDisplayMachine::displayModeWillChange()` |
| 270 | `IGAccelDisplayMachine::displayModeDidChange()` |

## `IOAccelEventMachine2`: Pure Virtual Slots (Named via `IOAccelEventMachineFast2`)

| Slot | Method |
|---:|---|
| 36 | `IOAccelEventMachineFast2::getClientTestEventFunc()` |
| 40 | `IOAccelEventMachineFast2::initEvent(IOAccelEvent*)` |
| 41 | `IOAccelEventMachineFast2::cleanEvent(IOAccelEvent*)` |
| 42 | `IOAccelEventMachineFast2::finishStamp(int)` |
| 43 | `IOAccelEventMachineFast2::finishAllStamps()` |
| 44 | `IOAccelEventMachineFast2::testStamp(int)` |
| 45 | `IOAccelEventMachineFast2::testAllStamps()` |
| 46 | `IOAccelEventMachineFast2::testAllStampsUnlocked()` |
| 47 | `IOAccelEventMachineFast2::finishEventUnlocked(IOAccelEvent*)` |
| 48 | `IOAccelEventMachineFast2::testEventUnlocked(IOAccelEvent*)` |
| 49 | `IOAccelEventMachineFast2::finishEvent(IOAccelEvent*)` |
| 50 | `IOAccelEventMachineFast2::testEvent(IOAccelEvent*)` |
| 51 | `IOAccelEventMachineFast2::finishEventExcluding(IOAccelEvent*, int)` |
| 52 | `IOAccelEventMachineFast2::testEventExcluding(IOAccelEvent*, int)` |
| 53 | `IOAccelEventMachineFast2::moveEvent(IOAccelEvent*, IOAccelEvent*)` |
| 54 | `IOAccelEventMachineFast2::copyEvent(IOAccelEvent*, IOAccelEvent*)` |
| 55 | `IOAccelEventMachineFast2::mergeEvent(IOAccelEvent*, IOAccelEvent*)` |
| 56 | `IOAccelEventMachineFast2::copyEventExcluding(IOAccelEvent*, IOAccelEvent*, int)` |
| 57 | `IOAccelEventMachineFast2::mergeEventExcluding(IOAccelEvent*, IOAccelEvent*, int)` |
| 58 | `IOAccelEventMachineFast2::setEventStamp(int, IOAccelEvent*)` |
| 59 | `IOAccelEventMachineFast2::incrementStamp(int)` |
| 60 | `IOAccelEventMachineFast2::writeStampCommand(int, IOAccelEventQueue*, vendevtCommandRec*)` |
| 61 | `IOAccelEventMachineFast2::writeEventStampCommand(int, IOAccelEventQueue*, IOAccelEvent*, vendevtCommandRec*)` |
| 62 | `IOAccelEventMachineFast2::writeEventBarrierCommand(IOAccelEventQueue*, IOAccelEvent*, vendevtBarrierRec*, int)` |
| 63 | `IOAccelEventMachineFast2::logCommandSubmission(int)` |
| 64 | `IOAccelEventMachineFast2::stampIsIncremented()` |
| 65 | `IOAccelEventMachineFast2::getStamp(int)` |
| 66 | `IOAccelEventMachineFast2::checkGPUProgress()` |
| 67 | `IOAccelEventMachineFast2::checkChannelProgress(int)` |
| 68 | `IOAccelEventMachineFast2::eventTimeout(int)` |
| 75 | `IOAccelEventMachineFast2::enableEventStampInterrupts(IOAccelEvent const*)` |
| 76 | `IOAccelEventMachineFast2::disableEventStampInterrupts(IOAccelEvent const*)` |
| 78 | `IOAccelEventMachineFast2::scrubEvent(IOAccelEvent*)` |
| 79 | `IOAccelEventMachineFast2::triage(char**, unsigned long long*)` |

## `IOAccelEventMachineFast2`: Pure Virtual Slots (Named via `IGAccelEventMachine`)

| Slot | Method |
|---:|---|
| 84 | `IGAccelEventMachine::writeStamp(int, vendevtCommandRec*, unsigned int)` |
| 85 | `IGAccelEventMachine::prepareBarrier(vendevtBarrierRec*)` |
| 86 | `IGAccelEventMachine::completeBarrier(vendevtBarrierRec*)` |
| 87 | `IGAccelEventMachine::writeBarrierElement(vendevtBarrierRec*, int, unsigned int)` |

## All `OSObject` Sizes in `IOAcceleratorFamily2` (`__DATA_CONST,__kalloc_type`)

| Class | Size (bytes) | Hex |
|---|---:|---|
| `IOAccel2DContext2` | 4352 | `0x1100` |
| `IOAccelAllocationInfo` | 1072 | `0x430` |
| `IOAccelBlockFence` | 224 | `0xe0` |
| `IOAccelBlockFencePort2` | 80 | `0x50` |
| `IOAccelBufferMemoryDescriptorPool2` | 432 | `0x1b0` |
| `IOAccelCLContext2` | 4328 | `0x10e8` |
| `IOAccelChannel2` | 112 | `0x70` |
| `IOAccelCommandBufferPool2` | 6328 | `0x18b8` |
| `IOAccelCommandQueue` | 1704 | `0x6a8` |
| `IOAccelContext2` | 4264 | `0x10a8` |
| `IOAccelContextEventFence` | 200 | `0xc8` |
| `IOAccelDevice2` | 392 | `0x188` |
| `IOAccelDeviceShmem` | 120 | `0x78` |
| `IOAccelDisplayMachine` | 376 | `0x178` |
| `IOAccelDisplayPipe` | 792 | `0x318` |
| `IOAccelDisplayPipeGammaTable2` | 32 | `0x20` |
| `IOAccelDisplayPipePostCSCGammaVID` | 64 | `0x40` |
| `IOAccelDisplayPipePreCSCLinearizationVID` | 64 | `0x40` |
| `IOAccelDisplayPipeTransaction2` | 440 | `0x1b8` |
| `IOAccelDisplayPipeUserClient2` | 424 | `0x1a8` |
| `IOAccelDrawable2` | 520 | `0x208` |
| `IOAccelEventFence` | 200 | `0xc8` |
| `IOAccelEventMachine2` | 240 | `0xf0` |
| `IOAccelEventMachineFast2` | 3376 | `0xd30` |
| `IOAccelExternalEvent` | 32 | `0x20` |
| `IOAccelExternalEventFence` | 208 | `0xd0` |
| `IOAccelFIFOChannel2` | 232 | `0xe8` |
| `IOAccelFenceMachine` | 144 | `0x90` |
| `IOAccelGLContext2` | 4664 | `0x1238` |
| `IOAccelGLDrawableUserClient` | 1648 | `0x670` |
| `IOAccelGPURestartReport2` | 136 | `0x88` |
| `IOAccelKernelMappedMemory` | 64 | `0x40` |
| `IOAccelLegacyDisplayMachine` | 504 | `0x1f8` |
| `IOAccelLegacyDisplayPipe` | 896 | `0x380` |
| `IOAccelLegacySurface` | 5040 | `0x13b0` |
| `IOAccelMTLEvent2` | 656 | `0x290` |
| `IOAccelMemory` | 176 | `0xb0` |
| `IOAccelMemoryAllocator2` | 120 | `0x78` |
| `IOAccelMemoryInfoUserClient` | 232 | `0xe8` |
| `IOAccelMemoryMap` | 280 | `0x118` |
| `IOAccelNamespace` | 48 | `0x30` |
| `IOAccelRangeAllocator` | 112 | `0x70` |
| `IOAccelRemoteMemory` | 208 | `0xd0` |
| `IOAccelResource2` | 384 | `0x180` |
| `IOAccelSegmentResourceList` | 88 | `0x58` |
| `IOAccelShared2` | 312 | `0x138` |
| `IOAccelSharedEventFence` | 216 | `0xd8` |
| `IOAccelSharedNamespace2` | 216 | `0xd8` |
| `IOAccelSharedUserClient2` | 360 | `0x168` |
| `IOAccelStatistics2` | 104 | `0x68` |
| `IOAccelSubmitter2` | 1384 | `0x568` |
| `IOAccelSurface` | 4920 | `0x1338` |
| `IOAccelSurfaceMTL` | 832 | `0x340` |
| `IOAccelSysMemory` | 408 | `0x198` |
| `IOAccelTask` | 600 | `0x258` |
| `IOAccelTraceStream2` | 96 | `0x60` |
| `IOAccelTraceStreamConnection` | 64 | `0x40` |
| `IOAccelVidMemory` | 272 | `0x110` |
| `IOAccelVideoContext2` | 4328 | `0x10e8` |
| `IOAccelerationUserClient` | 224 | `0xe0` |
| `IOAccelerator` | 136 | `0x88` |
| `IOGraphicsAccelerator2` | 3544 | `0xdd8` |
| `IOSurfaceMTLSharedEventFence` | 32 | `0x20` |

## Generated Kernel C++ Headers (`kernel/accel/generated/`)

- `IOGraphicsAccelerator2.h` — `IOGraphicsAccelerator2` (350 slots, 17 pure, 3544 B) + `static_assert`
- `IOGraphicsAccelerator2_pure.inc` — `RDNA4_PURE(...)` X-macro list of the 17 pure virtuals
- `IOAccelClasses.h` — `IOAccelMemory`, `IOAccelVidMemory`, `IOAccelResource2`, `IOAccelMemoryMap`, `IOAccelSubmitter2`, `IOAccelContext2`, `IOAccelGLContext2`, `IOAccel2DContext2`, `IOAccelSurface`
- `IOAccelEventMachineFast2.h` — `IOAccelEventMachine2` (240 B) + `IOAccelEventMachineFast2` (3376 B)
- `IOAccelDisplayPipe.h` — `IOAccelDisplayPipe` (306 slots, 792 B)
- `IOAccelDisplayMachine.h` — `IOAccelDisplayMachine` (284 slots, 2 pure, 376 B) + verified non-virtual exports
- `IOAccelTask.h` — `IOAccelTask` (51 slots, 600 B)
- `accel_stubs.inc` — Default `RDNA4*` stub subclasses for abstract `IOAccelClasses.h` classes
