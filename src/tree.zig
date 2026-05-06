pub const ExprTree = union(enum) {
    constant: f64,
    parameter: usize,
    uniop: struct {
        op: enum { sin, cos, exp, log, sqrt, neg },
        val: *const ExprTree,
    },
    binop: struct {
        op: enum { add, sub, mul, div, pow },
        lhs: *const ExprTree,
        rhs: *const ExprTree,
    },
};

pub fn x(comptime index: usize) ExprTree {
    return ExprTree{ .parameter = index };
}

pub fn c(comptime val: f64) ExprTree {
    return ExprTree{ .constant = val };
}

pub fn add(lhs: *const ExprTree, rhs: *const ExprTree) ExprTree {
    return ExprTree{ .binop = .{ .op = .add, .lhs = lhs, .rhs = rhs } };
}

pub fn sub(lhs: *const ExprTree, rhs: *const ExprTree) ExprTree {
    return ExprTree{ .binop = .{ .op = .sub, .lhs = lhs, .rhs = rhs } };
}

pub fn mul(lhs: *const ExprTree, rhs: *const ExprTree) ExprTree {
    return ExprTree{ .binop = .{ .op = .mul, .lhs = lhs, .rhs = rhs } };
}

pub fn div(lhs: *const ExprTree, rhs: *const ExprTree) ExprTree {
    return ExprTree{ .binop = .{ .op = .div, .lhs = lhs, .rhs = rhs } };
}

pub fn pow(lhs: *const ExprTree, rhs: *const ExprTree) ExprTree {
    return ExprTree{ .binop = .{ .op = .pow, .lhs = lhs, .rhs = rhs } };
}

pub fn neg(val: *const ExprTree) ExprTree {
    return ExprTree{ .uniop = .{ .op = .neg, .val = val } };
}

pub fn sin(val: *const ExprTree) ExprTree {
    return ExprTree{ .uniop = .{ .op = .sin, .val = val } };
}

pub fn cos(val: *const ExprTree) ExprTree {
    return ExprTree{ .uniop = .{ .op = .cos, .val = val } };
}

pub fn exp(val: *const ExprTree) ExprTree {
    return ExprTree{ .uniop = .{ .op = .exp, .val = val } };
}

pub fn log(val: *const ExprTree) ExprTree {
    return ExprTree{ .uniop = .{ .op = .log, .val = val } };
}

pub fn sqrt(val: *const ExprTree) ExprTree {
    return ExprTree{ .uniop = .{ .op = .sqrt, .val = val } };
}
