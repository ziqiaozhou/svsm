// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Copyright (c) Microsoft Corporation
//
// Author: Ziqiao Zhou <ziqiaozhou@microsoft.com>

use super::{PhysAddr, VirtAddr};
use vstd::prelude::*;
use vstd::std_specs::cmp::{PartialEqSpecImpl, PartialOrdSpec, PartialOrdSpecImpl};

verus! {

/// Assumptions for PartialOrd since it is derived and unverified.
#[verifier::assume_external_impl]
impl PartialOrdSpecImpl<VirtAddr> for VirtAddr {
    open spec fn obeys_partial_cmp_spec() -> bool {
        true
    }

    open spec fn partial_cmp_spec(&self, other: &VirtAddr) -> Option<core::cmp::Ordering> {
        PartialOrdSpec::partial_cmp_spec(&self@, &other@)
    }
}

/// Assumptions for PartialOrd since it is derived and unverified.
#[verifier::assume_external_impl]
impl PartialOrdSpecImpl<PhysAddr> for PhysAddr {
    open spec fn obeys_partial_cmp_spec() -> bool {
        true
    }

    open spec fn partial_cmp_spec(&self, other: &PhysAddr) -> Option<core::cmp::Ordering> {
        PartialOrdSpec::partial_cmp_spec(&self@, &other@)
    }
}

/// Assumptions for PartialEq since it is derived.
pub assume_specification[ <VirtAddr as PartialEq<VirtAddr>>::eq ](
    x: &VirtAddr,
    y: &VirtAddr,
) -> bool
;

/// Assumptions for PartialEq since it is derived.
#[verifier::assume_external_impl]
impl PartialEqSpecImpl<VirtAddr> for VirtAddr {
    open spec fn obeys_eq_spec() -> bool {
        true
    }

    open spec fn eq_spec(&self, other: &VirtAddr) -> bool {
        self@ == other@
    }
}

/// Assumptions for PartialEq since it is derived.
pub assume_specification[ <PhysAddr as PartialEq<PhysAddr>>::eq ](
    x: &PhysAddr,
    y: &PhysAddr,
) -> bool
;

/// Assumptions for PartialEq since it is derived.
#[verifier::assume_external_impl]
impl PartialEqSpecImpl<PhysAddr> for PhysAddr {
    open spec fn obeys_eq_spec() -> bool {
        true
    }

    open spec fn eq_spec(&self, other: &PhysAddr) -> bool {
        self@ == other@
    }
}

} // verus!
