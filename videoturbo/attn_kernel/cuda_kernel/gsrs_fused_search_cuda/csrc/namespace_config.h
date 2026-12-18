#pragma once

#ifndef FLASH_NAMESPACE_CONFIG_H
#define FLASH_NAMESPACE_CONFIG_H

#ifndef FLASH_NAMESPACE
#define FLASH_NAMESPACE videoturbo_gsrs_fused_search_flash
#endif

#define FLASH_NAMESPACE_ALIAS(name) FLASH_NAMESPACE::name
#define FLASH_NAMESPACE_SCOPE(content) namespace FLASH_NAMESPACE { content }

// Upstream Block-Sparse-Attention still contains a few hard-coded flash::
// qualifiers. Keep those source-level references local to this extension while
// retaining a distinct ABI namespace from the installed block_sparse_attn.
namespace FLASH_NAMESPACE {}
namespace flash = FLASH_NAMESPACE;

#endif
