import Lake
open Lake DSL

package RIA24D

require mathlib from git "https://github.com/leanprover-community/mathlib4.git" @ "v4.36.0"

@[default_target]
lean_lib RIA24D where
  roots := #[`RIA24D]
