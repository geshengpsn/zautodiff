const std = @import("std");
const tree = @import("tree.zig");
const eval = @import("eval.zig").eval;

const ExprTree = tree.ExprTree;

// Compile-time graph optimization plan:
// 1. Return stable `*const ExprTree` nodes using a `staticNode` helper, like grad.zig.
// 2. Recursively simplify children first, then apply local rewrite rules.
// 3. Start with conservative identity rules: `x + 0`, `0 + x`, `x - 0`,
//    `x * 1`, `1 * x`, `x / 1`, `pow(x, 1)`, `pow(x, 2)`, and `-(-x)`.
// 4. Add constant folding for unary and binary operations once identity rules are stable.
// 5. Keep extra fast-math-sensitive rules (`x - x`, `x / x`, `pow(x, 0)`) separate.
// 6. Expose explicit optimized compilation, e.g. `compileOptimized(simplify(expr))`,
//    instead of changing compile's default behavior immediately.
// 7. Verify with derivative-heavy expressions and asm_compare.zig, especially
//    `d/dx (x0^2 + x0*x1)` simplifying toward `2*x0 + x1`.

fn staticNode(comptime expr: ExprTree) *const ExprTree {
    return &struct {
        const value = expr;
    }.value;
}

pub fn simplify(comptime expr: *const ExprTree) *const ExprTree {
    return simplifyFixed(expr, 32);
}

fn simplifyFixed(comptime expr: *const ExprTree, comptime remaining: usize) *const ExprTree {
    if (remaining == 0) return expr;

    const once = comptime staticNode(simplifyValue(expr));
    if (sameExpr(expr, once)) return once;
    return simplifyFixed(once, remaining - 1);
}

fn simplifyValue(comptime expr: *const ExprTree) ExprTree {
    return switch (expr.*) {
        .constant => |v| tree.c(v),
        .parameter => |index| ExprTree{ .parameter = index },
        .uniop => |uni| simplifyUnary(uni.op, simplify(uni.val)),
        .binop => |bin| simplifyBinary(bin.op, simplify(bin.lhs), simplify(bin.rhs)),
    };
}

fn simplifyUnary(comptime op: anytype, comptime val: *const ExprTree) ExprTree {
    if (constantValue(val)) |v| {
        return tree.c(switch (op) {
            .sin => @sin(v),
            .cos => @cos(v),
            .exp => @exp(v),
            .log => @log(v),
            .sqrt => @sqrt(v),
            .neg => -v,
        });
    }

    return switch (op) {
        .neg => switch (val.*) {
            .uniop => |inner| if (inner.op == .neg) inner.val.* else tree.neg(val),
            else => tree.neg(val),
        },
        .sin => tree.sin(val),
        .cos => tree.cos(val),
        .exp => tree.exp(val),
        .log => tree.log(val),
        .sqrt => tree.sqrt(val),
    };
}

fn simplifyBinary(comptime op: anytype, comptime lhs: *const ExprTree, comptime rhs: *const ExprTree) ExprTree {
    if (constantValue(lhs)) |lhs_v| {
        if (constantValue(rhs)) |rhs_v| {
            return tree.c(switch (op) {
                .add => lhs_v + rhs_v,
                .sub => lhs_v - rhs_v,
                .mul => lhs_v * rhs_v,
                .div => lhs_v / rhs_v,
                .pow => std.math.pow(f64, lhs_v, rhs_v),
            });
        }
    }

    return switch (op) {
        .add => if (isConstant(lhs, 0.0))
            rhs.*
        else if (isConstant(rhs, 0.0))
            lhs.*
        else if (sameExpr(lhs, rhs))
            tree.mul(staticNode(tree.c(2.0)), lhs)
        else if (mergeAddConstants(lhs, rhs)) |merged|
            merged
        else
            tree.add(lhs, rhs),
        .sub => if (isConstant(rhs, 0.0))
            lhs.*
        else if (isConstant(lhs, 0.0))
            tree.neg(rhs)
        else
            tree.sub(lhs, rhs),
        .mul => if (isConstant(lhs, 0.0) or isConstant(rhs, 0.0))
            tree.c(0.0)
        else if (isConstant(lhs, 1.0))
            rhs.*
        else if (isConstant(rhs, 1.0))
            lhs.*
        else if (mergeMulConstants(lhs, rhs)) |merged|
            merged
        else
            tree.mul(lhs, rhs),
        .div => if (isConstant(rhs, 1.0))
            lhs.*
        else
            tree.div(lhs, rhs),
        .pow => if (isConstant(rhs, 1.0))
            lhs.*
        else if (isConstant(rhs, 2.0))
            tree.mul(lhs, lhs)
        else if (isConstant(rhs, 3.0)) blk: {
            const square = staticNode(tree.mul(lhs, lhs));
            break :blk tree.mul(square, lhs);
        } else tree.pow(lhs, rhs),
    };
}

const ConstTerm = struct {
    value: f64,
    rest: *const ExprTree,
};

const ConstFactor = struct {
    value: f64,
    rest: *const ExprTree,
};

fn constantValue(comptime expr: *const ExprTree) ?f64 {
    return switch (expr.*) {
        .constant => |v| v,
        else => null,
    };
}

fn isConstant(comptime expr: *const ExprTree, comptime value: f64) bool {
    return if (constantValue(expr)) |v| v == value else false;
}

fn constTerm(comptime expr: *const ExprTree) ?ConstTerm {
    return switch (expr.*) {
        .binop => |bin| if (bin.op == .add) blk: {
            if (constantValue(bin.lhs)) |v| break :blk .{ .value = v, .rest = bin.rhs };
            if (constantValue(bin.rhs)) |v| break :blk .{ .value = v, .rest = bin.lhs };
            break :blk null;
        } else null,
        else => null,
    };
}

fn constFactor(comptime expr: *const ExprTree) ?ConstFactor {
    return switch (expr.*) {
        .binop => |bin| if (bin.op == .mul) blk: {
            if (constantValue(bin.lhs)) |v| break :blk .{ .value = v, .rest = bin.rhs };
            if (constantValue(bin.rhs)) |v| break :blk .{ .value = v, .rest = bin.lhs };
            break :blk null;
        } else null,
        else => null,
    };
}

fn mergeAddConstants(comptime lhs: *const ExprTree, comptime rhs: *const ExprTree) ?ExprTree {
    if (constantValue(lhs)) |lhs_v| {
        if (constTerm(rhs)) |term| {
            return tree.add(staticNode(tree.c(lhs_v + term.value)), term.rest);
        }
    }
    if (constantValue(rhs)) |rhs_v| {
        if (constTerm(lhs)) |term| {
            return tree.add(staticNode(tree.c(rhs_v + term.value)), term.rest);
        }
    }
    return null;
}

fn mergeMulConstants(comptime lhs: *const ExprTree, comptime rhs: *const ExprTree) ?ExprTree {
    if (constantValue(lhs)) |lhs_v| {
        if (constFactor(rhs)) |factor| {
            return tree.mul(staticNode(tree.c(lhs_v * factor.value)), factor.rest);
        }
    }
    if (constantValue(rhs)) |rhs_v| {
        if (constFactor(lhs)) |factor| {
            return tree.mul(staticNode(tree.c(rhs_v * factor.value)), factor.rest);
        }
    }
    return null;
}

fn sameExpr(comptime lhs: *const ExprTree, comptime rhs: *const ExprTree) bool {
    return switch (lhs.*) {
        .constant => |lhs_v| switch (rhs.*) {
            .constant => |rhs_v| lhs_v == rhs_v,
            else => false,
        },
        .parameter => |lhs_index| switch (rhs.*) {
            .parameter => |rhs_index| lhs_index == rhs_index,
            else => false,
        },
        .uniop => |lhs_uni| switch (rhs.*) {
            .uniop => |rhs_uni| lhs_uni.op == rhs_uni.op and sameExpr(lhs_uni.val, rhs_uni.val),
            else => false,
        },
        .binop => |lhs_bin| switch (rhs.*) {
            .binop => |rhs_bin| lhs_bin.op == rhs_bin.op and
                sameExpr(lhs_bin.lhs, rhs_bin.lhs) and
                sameExpr(lhs_bin.rhs, rhs_bin.rhs),
            else => false,
        },
    };
}

fn expectSimplified(comptime expr: *const ExprTree, expected: f64, params: []const f64) !void {
    const simplified = simplify(expr);
    try std.testing.expectApproxEqAbs(expected, eval(simplified, params), 1e-12);
}

test "add identities" {
    try expectSimplified(&tree.add(&tree.x(0), &tree.c(0.0)), 3.0, &[_]f64{3.0});
    try expectSimplified(&tree.add(&tree.c(0.0), &tree.x(0)), 3.0, &[_]f64{3.0});
}

test "sub identity" {
    try expectSimplified(&tree.sub(&tree.x(0), &tree.c(0.0)), 3.0, &[_]f64{3.0});
}

test "mul identities" {
    try expectSimplified(&tree.mul(&tree.x(0), &tree.c(1.0)), 3.0, &[_]f64{3.0});
    try expectSimplified(&tree.mul(&tree.c(1.0), &tree.x(0)), 3.0, &[_]f64{3.0});
}

test "div identity" {
    try expectSimplified(&tree.div(&tree.x(0), &tree.c(1.0)), 3.0, &[_]f64{3.0});
}

test "pow identities" {
    try expectSimplified(&tree.pow(&tree.x(0), &tree.c(1.0)), 3.0, &[_]f64{3.0});
    try expectSimplified(&tree.pow(&tree.x(0), &tree.c(2.0)), 9.0, &[_]f64{3.0});
}

test "double neg" {
    try expectSimplified(&tree.neg(&tree.neg(&tree.x(0))), 3.0, &[_]f64{3.0});
}

test "nested identities" {
    try expectSimplified(
        &tree.add(
            &tree.mul(&tree.c(1.0), &tree.x(0)),
            &tree.sub(&tree.x(1), &tree.c(0.0)),
        ),
        5.0,
        &[_]f64{ 2.0, 3.0 },
    );
}

test "sameExpr" {
    try std.testing.expect(sameExpr(&tree.x(0), &tree.x(0)));
    try std.testing.expect(!sameExpr(&tree.x(0), &tree.x(1)));
    try std.testing.expect(sameExpr(
        &tree.add(&tree.x(0), &tree.c(1.0)),
        &tree.add(&tree.x(0), &tree.c(1.0)),
    ));
    try std.testing.expect(!sameExpr(
        &tree.add(&tree.x(0), &tree.c(1.0)),
        &tree.sub(&tree.x(0), &tree.c(1.0)),
    ));
}

test "fixed point keeps simplifying generated expressions" {
    try expectSimplified(
        &tree.add(
            &tree.mul(&tree.x(0), &tree.c(0.0)),
            &tree.mul(&tree.c(1.0), &tree.x(1)),
        ),
        3.0,
        &[_]f64{ 2.0, 3.0 },
    );
}

test "constant folding unary" {
    try expectSimplified(&tree.neg(&tree.c(3.0)), -3.0, &[_]f64{});
    try expectSimplified(&tree.sin(&tree.c(0.0)), 0.0, &[_]f64{});
    try expectSimplified(&tree.cos(&tree.c(0.0)), 1.0, &[_]f64{});
    try expectSimplified(&tree.exp(&tree.c(0.0)), 1.0, &[_]f64{});
    try expectSimplified(&tree.log(&tree.c(std.math.e)), 1.0, &[_]f64{});
    try expectSimplified(&tree.sqrt(&tree.c(9.0)), 3.0, &[_]f64{});
}

test "constant folding binary" {
    try expectSimplified(&tree.add(&tree.c(2.0), &tree.c(3.0)), 5.0, &[_]f64{});
    try expectSimplified(&tree.sub(&tree.c(2.0), &tree.c(3.0)), -1.0, &[_]f64{});
    try expectSimplified(&tree.mul(&tree.c(2.0), &tree.c(3.0)), 6.0, &[_]f64{});
    try expectSimplified(&tree.div(&tree.c(6.0), &tree.c(3.0)), 2.0, &[_]f64{});
    try expectSimplified(&tree.pow(&tree.c(2.0), &tree.c(3.0)), 8.0, &[_]f64{});
}

test "zero minus expression" {
    try expectSimplified(&tree.sub(&tree.c(0.0), &tree.x(0)), -3.0, &[_]f64{3.0});
}

test "pow cube" {
    try expectSimplified(&tree.pow(&tree.x(0), &tree.c(3.0)), 27.0, &[_]f64{3.0});
}

test "same addend" {
    try expectSimplified(&tree.add(&tree.x(0), &tree.x(0)), 6.0, &[_]f64{3.0});
}

test "merge add constants" {
    try expectSimplified(
        &tree.add(&tree.c(2.0), &tree.add(&tree.c(3.0), &tree.x(0))),
        9.0,
        &[_]f64{4.0},
    );
}

test "merge mul constants" {
    try expectSimplified(
        &tree.mul(&tree.c(2.0), &tree.mul(&tree.c(3.0), &tree.x(0))),
        24.0,
        &[_]f64{4.0},
    );
}
