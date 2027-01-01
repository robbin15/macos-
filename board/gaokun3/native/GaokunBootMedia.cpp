// SPDX-License-Identifier: BSD-2-Clause-Patent
// Called only at PID 1 boot mount boundaries, never from the pager or NVMe workloop.
#include <IOKit/IOBSD.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOKitKeys.h>
#include <IOKit/IOService.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <mach/mach_time.h>
#include <kern/clock.h>
#include <sys/errno.h>
#include <sys/systm.h>

extern "C" {
int gaokun_wait_boot_media(const char *, unsigned);
void gaokun_mount_summary(char *, size_t);
int gk_block_authenticates(IOService *, const char *, uint8_t *);
int native_verified_block_root_authorized(dev_t);
int native_verified_block_volume_device(const char *, dev_t *, char *, size_t);
int native_verified_block_manifest_sha384(dev_t, const char *, uint8_t *);
extern volatile int native_owner_root_accepted, native_owner_root_decision, native_owner_root_readonly;
extern volatile int native_owner_cache_stage, native_owner_cache_status, native_owner_cache_mount_status;
extern volatile int native_owner_cache_readonly, native_owner_cache_authorized;
extern volatile int native_owner_cache_root_recheck, native_owner_cache_native_union;
extern volatile int native_owner_boot_manifest_status, native_owner_data_stage, native_owner_data_status;
extern volatile dev_t native_owner_cache_selected_device, native_owner_cache_mounted_device;
}

namespace {
enum State : unsigned { NotRequested, Waiting, Published, NoMatch, Invalid, NoMemory };
unsigned states[3]; // p7 SystemOS, p8 AppOS, p9 Data
}

extern "C" int gaokun_wait_boot_media(const char *uuid, unsigned part) {
    if (part < 7 || part > 9 || !uuid || strlen(uuid) != 36) return EINVAL;
    auto &state = states[part-7];
    auto *query = IOService::serviceMatching("IOMedia");
    auto *properties = OSDictionary::withCapacity(1);
    auto *target = OSString::withCString(uuid);
    auto *bsd = OSString::withCString(kIOBSDNameKey);
    const bool ready = query && properties && target && bsd &&
        properties->setObject("UUID", target) &&
        query->setObject(kIOPropertyMatchKey, properties) &&
        query->setObject(kIOPropertyExistsMatchKey, bsd);
    OSSafeReleaseNULL(bsd);
    OSSafeReleaseNULL(target);
    OSSafeReleaseNULL(properties);
    if (!ready) {
        OSSafeReleaseNULL(query);
        __atomic_store_n(&state, NoMemory, __ATOMIC_RELEASE);
        return ENOMEM;
    }
    __atomic_store_n(&state, Waiting, __ATOMIC_RELEASE);
    const uint64_t begin = mach_absolute_time();
    // XNU checks the current matched set and arms the matching notification
    // while holding its notification lock. Existing volumes return immediately.
    auto *media = IOService::waitForMatchingService(query, 15ULL * 1000000000);
    query->release();
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - begin, &ns);
    State result = NoMatch;
    if (media) {
        auto *id = OSDynamicCast(OSString, media->getProperty("UUID"));
        auto *name = OSDynamicCast(OSString, media->getProperty(kIOBSDNameKey));
        const bool valid = !media->isInactive() && id && !strcmp(id->getCStringNoCopy(),uuid) &&
            name && name->getLength() && OSDynamicCast(OSNumber, media->getProperty(kIOBSDMajorKey)) &&
            OSDynamicCast(OSNumber, media->getProperty(kIOBSDMinorKey));
        result = valid ? Published : Invalid;
        media->release();
    }
    __atomic_store_n(&state, result, __ATOMIC_RELEASE);
    IOLog("GK3Media: p%u state=%u wait_us=%llu\n",part,unsigned(result),ns/1000);
    // This only establishes readiness. The following mount path must still
    // check uniqueness, provider, content verification and the mounted dev_t.
    return result == Published ? 0 : (result == NoMatch ? ENODEV : EINVAL);
}

extern "C" int native_verified_block_volume_device(const char *uuid, dev_t *device,
                                                    char *path, size_t size) {
    if (!uuid || !device || !path || size < 6 || strlen(uuid) != 36) return 0;
    *device = NODEV;
    path[0] = 0;

    auto *matching = IOService::serviceMatching("IOMedia");
    auto *properties = OSDictionary::withCapacity(1);
    auto *wanted = OSString::withCString(uuid);
    const bool ready = matching && properties && wanted &&
        properties->setObject("UUID", wanted) &&
        matching->setObject(kIOPropertyMatchKey, properties);
    OSSafeReleaseNULL(wanted);
    OSSafeReleaseNULL(properties);
    auto *iterator = ready ? IOService::getMatchingServices(matching) : nullptr;
    OSSafeReleaseNULL(matching);
    if (!iterator) return 0;

    unsigned matches = 0;
    bool authenticated = false;
    dev_t candidate = NODEV;
    char candidatePath[64] = {};
    while (OSObject *object = iterator->getNextObject()) {
        auto *media = OSDynamicCast(IOService, object);
        if (!media) continue;
        if (++matches != 1) {
            authenticated = false;
            break;
        }
        auto *identity = OSDynamicCast(OSString, media->getProperty("UUID"));
        auto *name = OSDynamicCast(OSString, media->getProperty(kIOBSDNameKey));
        auto *major = OSDynamicCast(OSNumber, media->getProperty(kIOBSDMajorKey));
        auto *minor = OSDynamicCast(OSNumber, media->getProperty(kIOBSDMinorKey));
        if (!identity || strcmp(identity->getCStringNoCopy(), uuid) || !name ||
            !major || !minor || !name->getLength() ||
            name->getLength() >= sizeof(candidatePath) - 6 ||
            name->getLength() >= size - 6) continue;
        if (major->unsigned64BitValue() > 255 ||
            minor->unsigned64BitValue() > 0xffffff) continue;
        candidate = static_cast<dev_t>(
            makedev(major->unsigned32BitValue(), minor->unsigned32BitValue()));
        if (!native_verified_block_root_authorized(candidate)) continue;
        snprintf(candidatePath, sizeof(candidatePath), "/dev/%s",
                 name->getCStringNoCopy());
        authenticated = true;
    }
    iterator->release();
    if (!authenticated || matches != 1) return 0;
    *device = candidate;
    strlcpy(path, candidatePath, size);
    return 1;
}

static int verifiedVolumeQuery(dev_t device, const char *expectedUuid,
                               uint8_t *manifestDigest) {
    auto *matching = IOService::serviceMatching("IOMedia");
    auto *properties = OSDictionary::withCapacity(2);
    auto *majorNumber = OSNumber::withNumber(
        static_cast<unsigned>(major(static_cast<uint32_t>(device))), 32);
    auto *minorNumber = OSNumber::withNumber(
        static_cast<unsigned>(minor(static_cast<uint32_t>(device))), 32);
    const bool ready = matching && properties && majorNumber && minorNumber &&
        properties->setObject(kIOBSDMajorKey, majorNumber) &&
        properties->setObject(kIOBSDMinorKey, minorNumber) &&
        matching->setObject(kIOPropertyMatchKey, properties);
    OSSafeReleaseNULL(minorNumber);
    OSSafeReleaseNULL(majorNumber);
    OSSafeReleaseNULL(properties);
    auto *iterator = ready ? IOService::getMatchingServices(matching) : nullptr;
    OSSafeReleaseNULL(matching);
    if (!iterator) return 0;

    bool authenticated = false;
    unsigned matches = 0;
    while (OSObject *object = iterator->getNextObject()) {
        auto *media = OSDynamicCast(IOService, object);
        if (!media) continue;
        if (++matches != 1) {
            authenticated = false;
            break;
        }
        auto *uuid = OSDynamicCast(OSString, media->getProperty("UUID"));
        if (!uuid || uuid->getLength() != 36 ||
            (expectedUuid && strcmp(expectedUuid, uuid->getCStringNoCopy()))) continue;
        unsigned depth = 0;
        for (auto *provider = media; provider && depth < 64;
             provider = provider->getProvider(), ++depth) {
            const int result = gk_block_authenticates(
                provider, uuid->getCStringNoCopy(), manifestDigest);
            if (result >= 0) {
                authenticated = result == 1;
                break;
            }
        }
    }
    iterator->release();
    if (!authenticated || matches != 1) {
        if (manifestDigest) bzero(manifestDigest, 48);
        return 0;
    }
    return 1;
}

extern "C" int native_verified_block_root_authorized(dev_t device) {
    return device != NODEV && verifiedVolumeQuery(device, nullptr, nullptr);
}

extern "C" int native_verified_block_manifest_sha384(dev_t device,
                                                     const char *uuid,
                                                     uint8_t digest[48]) {
    if (!digest) return 0;
    bzero(digest, 48);
    return uuid && strlen(uuid) == 36 &&
        verifiedVolumeQuery(device, uuid, digest);
}

extern "C" void gaokun_mount_summary(char *buf, size_t size) {
    if (!buf || !size) return;
    snprintf(buf, size,
        "GK3Mount p7=%u p8=%u p9=%u root=%d/%d ro=%d cache=%d/%d mount=%d "
        "dev=%x/%x ro=%d union=%d auth=%d recheck=%d manifest=%d Data=%d/%d\n",
        __atomic_load_n(&states[0],__ATOMIC_ACQUIRE), __atomic_load_n(&states[1],__ATOMIC_ACQUIRE),
        __atomic_load_n(&states[2],__ATOMIC_ACQUIRE),native_owner_root_decision,native_owner_root_accepted,
        native_owner_root_readonly,native_owner_cache_stage,native_owner_cache_status,
        native_owner_cache_mount_status,unsigned(native_owner_cache_selected_device),
        unsigned(native_owner_cache_mounted_device),native_owner_cache_readonly,native_owner_cache_native_union,
        native_owner_cache_authorized,native_owner_cache_root_recheck,native_owner_boot_manifest_status,
        native_owner_data_stage,native_owner_data_status);
}
