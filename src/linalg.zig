const std = @import("std");
const tree = @import("tree.zig");
const eval = @import("eval.zig").eval;

const ExprTree = tree.ExprTree;

fn staticNode(comptime expr: ExprTree) *const ExprTree {
    return &struct {
        const value = expr;
    }.value;
}

pub fn Vec(comptime len: usize) type {
    return struct {
        pub const length = len;

        exprs: [len]ExprTree,

        pub fn at(self: *const @This(), comptime index: usize) *const ExprTree {
            comptime std.debug.assert(index < len);
            return &self.exprs[index];
        }
    };
}

pub fn Mat(comptime rows: usize, comptime cols: usize) type {
    return struct {
        pub const row_count = rows;
        pub const col_count = cols;

        exprs: [rows * cols]ExprTree,

        pub fn at(self: *const @This(), comptime row: usize, comptime col: usize) *const ExprTree {
            comptime {
                std.debug.assert(row < rows);
                std.debug.assert(col < cols);
            }
            return &self.exprs[row * cols + col];
        }
    };
}

pub fn vec(comptime exprs: anytype) Vec(exprs.len) {
    return .{ .exprs = exprs };
}

pub fn mat(comptime rows: usize, comptime cols: usize, comptime exprs: [rows * cols]ExprTree) Mat(rows, cols) {
    return .{ .exprs = exprs };
}

pub fn zeros(comptime len: usize) Vec(len) {
    var result: [len]ExprTree = undefined;
    inline for (0..len) |i| {
        result[i] = tree.c(0.0);
    }
    return .{ .exprs = result };
}

pub fn matZeros(comptime rows: usize, comptime cols: usize) Mat(rows, cols) {
    var result: [rows * cols]ExprTree = undefined;
    inline for (0..rows * cols) |i| {
        result[i] = tree.c(0.0);
    }
    return .{ .exprs = result };
}

pub fn matIdentity(comptime size: usize) Mat(size, size) {
    var result: [size * size]ExprTree = undefined;
    inline for (0..size) |row| {
        inline for (0..size) |col| {
            result[row * size + col] = tree.c(if (row == col) 1.0 else 0.0);
        }
    }
    return .{ .exprs = result };
}

pub fn vecAdd(comptime len: usize, a: *const Vec(len), b: *const Vec(len)) Vec(len) {
    var result: [len]ExprTree = undefined;
    inline for (0..len) |i| {
        result[i] = tree.add(a.at(i), b.at(i));
    }
    return .{ .exprs = result };
}

pub fn vecSub(comptime len: usize, a: *const Vec(len), b: *const Vec(len)) Vec(len) {
    var result: [len]ExprTree = undefined;
    inline for (0..len) |i| {
        result[i] = tree.sub(a.at(i), b.at(i));
    }
    return .{ .exprs = result };
}

pub fn vecNeg(comptime len: usize, v: *const Vec(len)) Vec(len) {
    var result: [len]ExprTree = undefined;
    inline for (0..len) |i| {
        result[i] = tree.neg(v.at(i));
    }
    return .{ .exprs = result };
}

pub fn vecTranspose(comptime len: usize, v: *const Vec(len)) Mat(1, len) {
    var result: [len]ExprTree = undefined;
    inline for (0..len) |i| {
        result[i] = v.at(i).*;
    }
    return .{ .exprs = result };
}

pub fn dot(comptime len: usize, comptime a: *const Vec(len), comptime b: *const Vec(len)) *const ExprTree {
    comptime std.debug.assert(len > 0);
    return dotFrom(len, a, b, 0);
}

pub fn matVec(comptime rows: usize, comptime cols: usize, comptime m: *const Mat(rows, cols), comptime v: *const Vec(cols)) Vec(rows) {
    comptime std.debug.assert(cols > 0);

    var result: [rows]ExprTree = undefined;
    inline for (0..rows) |row| {
        result[row] = matVecRowFrom(rows, cols, m, v, row, 0).*;
    }
    return .{ .exprs = result };
}

pub fn matMul(comptime rows: usize, comptime inner: usize, comptime cols: usize, comptime a: *const Mat(rows, inner), comptime b: *const Mat(inner, cols)) Mat(rows, cols) {
    comptime std.debug.assert(inner > 0);

    var result: [rows * cols]ExprTree = undefined;
    inline for (0..rows) |row| {
        inline for (0..cols) |col| {
            result[row * cols + col] = matMulCellFrom(rows, inner, cols, a, b, row, col, 0).*;
        }
    }
    return .{ .exprs = result };
}

fn dotFrom(comptime len: usize, comptime a: *const Vec(len), comptime b: *const Vec(len), comptime index: usize) *const ExprTree {
    comptime std.debug.assert(index < len);

    const product = comptime staticNode(tree.mul(a.at(index), b.at(index)));
    if (index == len - 1) return product;

    const rest = comptime dotFrom(len, a, b, index + 1);
    return staticNode(tree.add(product, rest));
}

fn matVecRowFrom(comptime rows: usize, comptime cols: usize, comptime m: *const Mat(rows, cols), comptime v: *const Vec(cols), comptime row: usize, comptime col: usize) *const ExprTree {
    comptime {
        std.debug.assert(row < rows);
        std.debug.assert(col < cols);
    }

    const product = comptime staticNode(tree.mul(m.at(row, col), v.at(col)));
    if (col == cols - 1) return product;

    const rest = comptime matVecRowFrom(rows, cols, m, v, row, col + 1);
    return staticNode(tree.add(product, rest));
}

fn matMulCellFrom(comptime rows: usize, comptime inner: usize, comptime cols: usize, comptime a: *const Mat(rows, inner), comptime b: *const Mat(inner, cols), comptime row: usize, comptime col: usize, comptime index: usize) *const ExprTree {
    comptime {
        std.debug.assert(row < rows);
        std.debug.assert(col < cols);
        std.debug.assert(index < inner);
    }

    const product = comptime staticNode(tree.mul(a.at(row, index), b.at(index, col)));
    if (index == inner - 1) return product;

    const rest = comptime matMulCellFrom(rows, inner, cols, a, b, row, col, index + 1);
    return staticNode(tree.add(product, rest));
}

test "Vec" {
    const v = vec(.{ tree.x(0), tree.c(2.0), tree.x(1) });

    try std.testing.expectEqual(@as(usize, 3), @TypeOf(v).length);
    try std.testing.expectEqual(@as(usize, 0), v.at(0).parameter);
    try std.testing.expectEqual(@as(f64, 2.0), v.at(1).constant);
    try std.testing.expectEqual(@as(usize, 1), v.at(2).parameter);
}

test "Mat" {
    const m = mat(2, 3, .{
        tree.x(0),   tree.x(1),   tree.x(2),
        tree.c(3.0), tree.c(4.0), tree.c(5.0),
    });

    try std.testing.expectEqual(@as(usize, 2), @TypeOf(m).row_count);
    try std.testing.expectEqual(@as(usize, 3), @TypeOf(m).col_count);
    try std.testing.expectEqual(@as(usize, 0), m.at(0, 0).parameter);
    try std.testing.expectEqual(@as(usize, 2), m.at(0, 2).parameter);
    try std.testing.expectEqual(@as(f64, 3.0), m.at(1, 0).constant);
    try std.testing.expectEqual(@as(f64, 5.0), m.at(1, 2).constant);
}

test "zeros" {
    const v = zeros(3);
    const m = matZeros(2, 2);

    inline for (0..3) |i| {
        try std.testing.expectEqual(@as(f64, 0.0), v.at(i).constant);
    }
    inline for (0..2) |row| {
        inline for (0..2) |col| {
            try std.testing.expectEqual(@as(f64, 0.0), m.at(row, col).constant);
        }
    }
}

test "matIdentity" {
    const m = matIdentity(3);

    inline for (0..3) |row| {
        inline for (0..3) |col| {
            const expected: f64 = if (row == col) 1.0 else 0.0;
            try std.testing.expectEqual(expected, m.at(row, col).constant);
        }
    }
}

test "vecAdd" {
    const a = vec(.{ tree.x(0), tree.c(2.0), tree.x(1) });
    const b = vec(.{ tree.c(3.0), tree.x(1), tree.c(4.0) });
    const result = vecAdd(3, &a, &b);
    const params = [_]f64{ 5.0, 7.0 };

    try std.testing.expectApproxEqAbs(8.0, eval(result.at(0), &params), 1e-12);
    try std.testing.expectApproxEqAbs(9.0, eval(result.at(1), &params), 1e-12);
    try std.testing.expectApproxEqAbs(11.0, eval(result.at(2), &params), 1e-12);
}

test "vecSub" {
    const a = vec(.{ tree.x(0), tree.c(2.0), tree.x(1) });
    const b = vec(.{ tree.c(3.0), tree.x(1), tree.c(4.0) });
    const result = vecSub(3, &a, &b);
    const params = [_]f64{ 5.0, 7.0 };

    try std.testing.expectApproxEqAbs(2.0, eval(result.at(0), &params), 1e-12);
    try std.testing.expectApproxEqAbs(-5.0, eval(result.at(1), &params), 1e-12);
    try std.testing.expectApproxEqAbs(3.0, eval(result.at(2), &params), 1e-12);
}

test "vecNeg" {
    const v = vec(.{ tree.x(0), tree.c(2.0), tree.x(1) });
    const result = vecNeg(3, &v);
    const params = [_]f64{ 5.0, 7.0 };

    try std.testing.expectApproxEqAbs(-5.0, eval(result.at(0), &params), 1e-12);
    try std.testing.expectApproxEqAbs(-2.0, eval(result.at(1), &params), 1e-12);
    try std.testing.expectApproxEqAbs(-7.0, eval(result.at(2), &params), 1e-12);
}

test "vecTranspose" {
    const v = vec(.{ tree.x(0), tree.c(2.0), tree.x(1) });
    const result = vecTranspose(3, &v);

    try std.testing.expectEqual(@as(usize, 1), @TypeOf(result).row_count);
    try std.testing.expectEqual(@as(usize, 3), @TypeOf(result).col_count);
    try std.testing.expectEqual(@as(usize, 0), result.at(0, 0).parameter);
    try std.testing.expectEqual(@as(f64, 2.0), result.at(0, 1).constant);
    try std.testing.expectEqual(@as(usize, 1), result.at(0, 2).parameter);
}

test "dot" {
    const result = dot(
        3,
        &vec(.{ tree.x(0), tree.c(2.0), tree.x(1) }),
        &vec(.{ tree.c(3.0), tree.x(1), tree.c(4.0) }),
    );

    try std.testing.expectApproxEqAbs(57.0, eval(result, &[_]f64{ 5.0, 7.0 }), 1e-12);
}

test "matVec" {
    const result = matVec(
        2,
        3,
        &mat(2, 3, .{
            tree.x(0),   tree.c(2.0), tree.x(1),
            tree.c(3.0), tree.x(2),   tree.c(4.0),
        }),
        &vec(.{ tree.c(5.0), tree.x(1), tree.x(0) }),
    );
    const params = [_]f64{ 6.0, 7.0, 8.0 };

    try std.testing.expectEqual(@as(usize, 2), @TypeOf(result).length);
    try std.testing.expectApproxEqAbs(86.0, eval(result.at(0), &params), 1e-12);
    try std.testing.expectApproxEqAbs(95.0, eval(result.at(1), &params), 1e-12);
}

test "matMul" {
    const result = matMul(
        2,
        3,
        2,
        &mat(2, 3, .{
            tree.x(0),   tree.c(2.0), tree.x(1),
            tree.c(3.0), tree.x(2),   tree.c(4.0),
        }),
        &mat(3, 2, .{
            tree.c(5.0), tree.x(1),
            tree.x(0),   tree.c(6.0),
            tree.c(7.0), tree.x(2),
        }),
    );
    const params = [_]f64{ 2.0, 3.0, 4.0 };

    try std.testing.expectEqual(@as(usize, 2), @TypeOf(result).row_count);
    try std.testing.expectEqual(@as(usize, 2), @TypeOf(result).col_count);
    try std.testing.expectApproxEqAbs(35.0, eval(result.at(0, 0), &params), 1e-12);
    try std.testing.expectApproxEqAbs(30.0, eval(result.at(0, 1), &params), 1e-12);
    try std.testing.expectApproxEqAbs(51.0, eval(result.at(1, 0), &params), 1e-12);
    try std.testing.expectApproxEqAbs(49.0, eval(result.at(1, 1), &params), 1e-12);
}
