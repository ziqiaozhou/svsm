// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Copyright (c) Microsoft Corporation
//
// Author: Ziqiao Zhou <ziqiaozhou@microsoft.com>

use vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator;

verus! {

impl<const N: usize> SlabPage<N> {
    proof fn lemma_free_bounds(tracked &self, tracked vaddr: VirtAddr)
        requires
            self.req_free(),
        ensures
            (self.vaddr@ <= vaddr@) == (self.vaddr.offset() <= vaddr.offset()),
            forall|end: VirtAddr| #[trigger]
                self.vaddr.spec_add_ensures(PAGE_SIZE, end) ==> ((self.vaddr@ <= vaddr@ < end@) == (
                0 <= vaddr.offset() - self.vaddr.offset() < PAGE_SIZE)),
            0 <= vaddr.offset() - self.vaddr.offset() < PAGE_SIZE ==> 0 <= (vaddr.offset()
                - self.vaddr.offset()) / N as int / 64 < 2,
    {
        broadcast use group_addr_proofs;

        use_type_invariant(&self.vaddr);
        use_type_invariant(&vaddr);

        let offset = vaddr.offset() - self.vaddr.offset();
        if 0 <= offset < PAGE_SIZE {
            lemma_div_is_ordered_by_denominator(offset, 32, N as int);
        }
    }
}

} // verus!
