//! By convention, root.zig is the root source file when making a package.
const std = @import("std");
pub const ExprTree = @import("tree.zig").ExprTree;
pub const f = @import("tree.zig");
pub const linalg = @import("linalg.zig");
pub const compile = @import("compile.zig").compile;
pub const eval = @import("eval.zig").eval;
pub const diff = @import("grad.zig").diff;
pub const grad = @import("grad.zig").grad;
pub const simplify = @import("simplify.zig").simplify;

test {
    _ = @import("compile.zig");
    _ = @import("eval.zig");
    _ = @import("grad.zig");
    _ = @import("linalg.zig");
    _ = @import("simplify.zig");
    _ = @import("tree.zig");
}
