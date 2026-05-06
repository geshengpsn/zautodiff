const std = @import("std");
const Io = std.Io;
const ad = @import("zautodiff");
const f = ad.f;

const sigmoid_expr = f.div(
    &f.c(1.0),
    &f.add(&f.c(1.0), &f.exp(&f.neg(&f.x(0)))),
);
const sigmoid_diff_expr = ad.diff(&sigmoid_expr, 0);
const sigmoid = ad.compile(&sigmoid_expr);
const sigmoid_diff = ad.compile(sigmoid_diff_expr);

fn writeRow(writer: *Io.Writer, x: f64, y: f64, dy: f64) !void {
    try writer.print("{d:.3}\t{d:.12}\t{d:.12}\n", .{ x, y, dy });
}

pub fn main(init: std.process.Init) !void {
    var stdout_buffer: [1024]u8 = undefined;
    var stdout_file_writer: Io.File.Writer = .init(.stdout(), init.io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    try stdout.writeAll("x\tsigmoid(x)\td/dx\n");
    for (0..21) |i| {
        const x = (@as(f64, @floatFromInt(i)) - 10.0) / 2.0;
        const params = [_]f64{x};
        try writeRow(stdout, x, sigmoid(&params), sigmoid_diff(&params));
    }
}

test "main example values" {
    const y = sigmoid(&[_]f64{0.0});
    try std.testing.expectApproxEqAbs(0.5, y, std.math.floatEps(f64));
}
