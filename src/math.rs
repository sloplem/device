use std::{num::NonZeroU32, ops::{Mul, MulAssign}};

// Re-export glam types
pub use glam::{Vec2, Vec3, Vec4, Mat4, Quat, Vec4Swizzles};

// Type aliases
pub type Vec2f = Vec2;
pub type Vec3f = Vec3;
pub type Vec4f = Vec4;

// Vec3 extension for axis unit vectors
pub trait Vec3Ext {
  fn x_axis() -> Unit<Vec3>;
  fn y_axis() -> Unit<Vec3>;
  fn z_axis() -> Unit<Vec3>;
  fn zeros() -> Vec3;
}

impl Vec3Ext for Vec3 {
  fn x_axis() -> Unit<Vec3> {
    Unit(Vec3::X)
  }

  fn y_axis() -> Unit<Vec3> {
    Unit(Vec3::Y)
  }

  fn z_axis() -> Unit<Vec3> {
    Unit(Vec3::Z)
  }

  fn zeros() -> Vec3 {
    Vec3::ZERO
  }
}

// Vec2 extension
pub trait Vec2Ext {
  fn zeros() -> Vec2;
}

impl Vec2Ext for Vec2 {
  fn zeros() -> Vec2 {
    Vec2::ZERO
  }
}

// Generic Vector2<T> for non-f32 types (like Mirror)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vector2<T> {
  pub x: T,
  pub y: T,
}

impl<T> Vector2<T> {
  pub const fn new(x: T, y: T) -> Self {
    Self { x, y }
  }
}

// Size type (Vector2<NonZeroU32>)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
  pub x: NonZeroU32,
  pub y: NonZeroU32,
}

impl Size {
  pub const fn new(x: NonZeroU32, y: NonZeroU32) -> Self {
    Self { x, y }
  }
}

// Mat1x2f is essentially just two floats, use Vec2
pub type Mat1x2f = Vec2;

// Mat4f - 4x4 matrix (direct mapping to glam::Mat4)
pub type Mat4f = Mat4;

// Mat3x4f - 3 rows, 4 columns (same GPU layout as Mat4, 4th row ignored)
// For WGSL mat4x3f which is 4 columns × 3 rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3x4f {
  pub cols: [Vec4; 4],
}

impl Mat3x4f {
  pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
    Self { cols: [c0, c1, c2, c3] }
  }

  pub fn from_mat4(m: Mat4) -> Self {
    Self {
      cols: [
        m.col(0),
        m.col(1),
        m.col(2),
        m.col(3),
      ],
    }
  }
}

impl Default for Mat3x4f {
  fn default() -> Self {
    Self::from_cols(
      Vec4::new(1.0, 0.0, 0.0, 0.0),
      Vec4::new(0.0, 1.0, 0.0, 0.0),
      Vec4::new(0.0, 0.0, 1.0, 0.0),
      Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
  }
}

// Mat3f - 3x3 matrix with GPU-compatible layout (3 columns of vec4)
// For WGSL mat3x3f
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3f {
  // Each column is stored as Vec3 but will be written with vec4 alignment
  pub cols: [Vec3; 3],
}

impl Mat3f {
  pub const fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
    Self { cols: [c0, c1, c2] }
  }

  pub fn identity() -> Self {
    Self::from_cols(
      Vec3::new(1.0, 0.0, 0.0),
      Vec3::new(0.0, 1.0, 0.0),
      Vec3::new(0.0, 0.0, 1.0),
    )
  }

  pub fn from_diagonal(diag: Vec3) -> Self {
    Self::from_cols(
      Vec3::new(diag.x, 0.0, 0.0),
      Vec3::new(0.0, diag.y, 0.0),
      Vec3::new(0.0, 0.0, diag.z),
    )
  }

  pub fn new_rotation(angle: f32) -> Self {
    let (sin, cos) = angle.sin_cos();
    Self::from_cols(
      Vec3::new(cos, sin, 0.0),
      Vec3::new(-sin, cos, 0.0),
      Vec3::new(0.0, 0.0, 1.0),
    )
  }

  pub fn new_translation(v: &Vec2) -> Self {
    Self::from_cols(
      Vec3::new(1.0, 0.0, 0.0),
      Vec3::new(0.0, 1.0, 0.0),
      Vec3::new(v.x, v.y, 1.0),
    )
  }

  pub fn new_scaling(scale: f32) -> Self {
    Self::from_cols(
      Vec3::new(scale, 0.0, 0.0),
      Vec3::new(0.0, scale, 0.0),
      Vec3::new(0.0, 0.0, 1.0),
    )
  }

  pub fn new_nonuniform_scaling(scale: &Vec2) -> Self {
    Self::from_cols(
      Vec3::new(scale.x, 0.0, 0.0),
      Vec3::new(0.0, scale.y, 0.0),
      Vec3::new(0.0, 0.0, 1.0),
    )
  }

  pub fn append_translation(&self, v: &Vec2) -> Self {
    *self * Self::new_translation(v)
  }

  pub fn prepend_scaling(&self, scale: f32) -> Self {
    Self::new_scaling(scale) * *self
  }

  pub fn prepend_translation(&self, v: &Vec2) -> Self {
    Self::new_translation(v) * *self
  }

  pub fn to_homogeneous(&self) -> Mat4f {
    Mat4::from_cols(
      Vec4::new(self.cols[0].x, self.cols[0].y, self.cols[0].z, 0.0),
      Vec4::new(self.cols[1].x, self.cols[1].y, self.cols[1].z, 0.0),
      Vec4::new(self.cols[2].x, self.cols[2].y, self.cols[2].z, 0.0),
      Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
  }

  pub fn to_affine(self) -> Mat2x3f {
    Mat2x3f::from_cols(
      Vec2::new(self.cols[0].x, self.cols[0].y),
      Vec2::new(self.cols[1].x, self.cols[1].y),
      Vec2::new(self.cols[2].x, self.cols[2].y),
    )
  }

  pub fn append_scaling(&self, scale: f32) -> Self {
    *self * Self::new_scaling(scale)
  }

  pub fn append_nonuniform_scaling(&self, scale: &Vec2) -> Self {
    *self * Self::new_nonuniform_scaling(scale)
  }

  pub fn transpose(&self) -> Self {
    Self::from_cols(
      Vec3::new(self.cols[0].x, self.cols[1].x, self.cols[2].x),
      Vec3::new(self.cols[0].y, self.cols[1].y, self.cols[2].y),
      Vec3::new(self.cols[0].z, self.cols[1].z, self.cols[2].z),
    )
  }
}

impl Default for Mat3f {
  fn default() -> Self {
    Self::identity()
  }
}

impl Mul for Mat3f {
  type Output = Self;

  fn mul(self, rhs: Self) -> Self {
    // Column-major matrix multiplication
    let mut result = [[0.0f32; 3]; 3];
    for j in 0..3 {
      for i in 0..3 {
        result[j][i] = self.cols[0][i] * rhs.cols[j][0]
          + self.cols[1][i] * rhs.cols[j][1]
          + self.cols[2][i] * rhs.cols[j][2];
      }
    }
    Self::from_cols(
      Vec3::new(result[0][0], result[0][1], result[0][2]),
      Vec3::new(result[1][0], result[1][1], result[1][2]),
      Vec3::new(result[2][0], result[2][1], result[2][2]),
    )
  }
}

impl MulAssign for Mat3f {
  fn mul_assign(&mut self, rhs: Self) {
    *self = *self * rhs;
  }
}

// Mat3x2f - 3 rows, 2 columns
// For WGSL mat2x3f which is 2 columns × 3 rows (each column padded to vec4)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat3x2f {
  pub cols: [Vec3; 2],
}

impl Mat3x2f {
  pub const fn from_cols(c0: Vec3, c1: Vec3) -> Self {
    Self { cols: [c0, c1] }
  }
}

// Mat2x3f - 2 rows, 3 columns
// For WGSL mat3x2f which is 3 columns × 2 rows
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat2x3f {
  pub cols: [Vec2; 3],
}

impl Mat2x3f {
  pub const fn from_cols(c0: Vec2, c1: Vec2, c2: Vec2) -> Self {
    Self { cols: [c0, c1, c2] }
  }
}

// Unit quaternion wrapper with powf support
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitQuaternion {
  pub quat: Quat,
}

impl UnitQuaternion {
  pub fn identity() -> Self {
    Self { quat: Quat::IDENTITY }
  }

  pub fn from_axis_angle(axis: Unit<Vec3>, angle: f32) -> Self {
    Self {
      quat: Quat::from_axis_angle(axis.0, angle),
    }
  }

  /// Quaternion power: q^t
  /// For unit quaternions, this is equivalent to scaling the rotation angle by t
  pub fn powf(self, t: f32) -> Self {
    // For unit quaternion representing rotation by angle θ around axis n:
    // q = cos(θ/2) + sin(θ/2) * n
    // q^t = cos(t*θ/2) + sin(t*θ/2) * n

    let (axis, angle) = self.quat.to_axis_angle();
    Self {
      quat: Quat::from_axis_angle(axis, angle * t),
    }
  }

  pub fn to_homogeneous(self) -> Mat4f {
    Mat4::from_quat(self.quat)
  }
}

impl Default for UnitQuaternion {
  fn default() -> Self {
    Self::identity()
  }
}

// Unit vector wrapper
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unit<T>(pub T);

impl Unit<Vec3> {
  pub fn new_normalize(v: Vec3) -> Self {
    Self(v.normalize())
  }

  pub fn new_unchecked(v: Vec3) -> Self {
    Self(v)
  }
}

// Rotation2 wrapper for 2D rotations
pub struct Rotation2 {
  angle: f32,
}

impl Rotation2 {
  pub fn new(angle: f32) -> Self {
    Self { angle }
  }

  pub fn to_homogeneous(&self) -> Mat3f {
    Mat3f::new_rotation(self.angle)
  }
}

// Translation2 wrapper for 2D translations
pub struct Translation2 {
  pub vector: Vec2,
}

impl Translation2 {
  pub fn to_homogeneous(&self) -> Mat3f {
    Mat3f::new_translation(&self.vector)
  }
}

impl From<Vec2> for Translation2 {
  fn from(v: Vec2) -> Self {
    Self { vector: v }
  }
}

// Translation3 wrapper for 3D translations
pub struct Translation3 {
  pub vector: Vec3,
}

impl Translation3 {
  pub fn to_homogeneous(&self) -> Mat4f {
    Mat4::from_translation(self.vector)
  }
}

impl From<Vec3> for Translation3 {
  fn from(v: Vec3) -> Self {
    Self { vector: v }
  }
}

// Mat4f extensions
pub trait Mat4Ext {
  fn new_nonuniform_scaling(scale: &Vec3) -> Mat4;
  fn from_axis_angle(axis: Unit<Vec3>, angle: f32) -> Mat4;
  fn append_translation(&self, v: &Vec3) -> Mat4;
  fn to_affine(self) -> Mat3x4f;
  fn is_identity(&self, epsilon: f32) -> bool;
  fn zeros() -> Mat4;
}

impl Mat4Ext for Mat4 {
  fn new_nonuniform_scaling(scale: &Vec3) -> Mat4 {
    Mat4::from_scale(*scale)
  }

  fn from_axis_angle(axis: Unit<Vec3>, angle: f32) -> Mat4 {
    Mat4::from_axis_angle(axis.0, angle)
  }

  fn append_translation(&self, v: &Vec3) -> Mat4 {
    *self * Mat4::from_translation(*v)
  }

  fn to_affine(self) -> Mat3x4f {
    // Extract first 3 rows, use standard affine padding (0, 0, 0, 1)
    Mat3x4f {
      cols: [
        Vec4::new(self.col(0).x, self.col(0).y, self.col(0).z, 0.0),
        Vec4::new(self.col(1).x, self.col(1).y, self.col(1).z, 0.0),
        Vec4::new(self.col(2).x, self.col(2).y, self.col(2).z, 0.0),
        Vec4::new(self.col(3).x, self.col(3).y, self.col(3).z, 1.0),
      ],
    }
  }

  fn is_identity(&self, epsilon: f32) -> bool {
    self.abs_diff_eq(Mat4::IDENTITY, epsilon)
  }

  fn zeros() -> Mat4 {
    Mat4::ZERO
  }
}

// vector! macro replacement
#[macro_export]
macro_rules! vector {
  ($x:expr, $y:expr) => {
    $crate::math::Vec2::new($x, $y)
  };
  ($x:expr, $y:expr, $z:expr) => {
    $crate::math::Vec3::new($x, $y, $z)
  };
  ($x:expr, $y:expr, $z:expr, $w:expr) => {
    $crate::math::Vec4::new($x, $y, $z, $w)
  };
}

// matrix! macro replacement
// nalgebra matrix! uses row-major syntax but stores column-major
#[macro_export]
macro_rules! matrix {
  // 3x2 matrix (3 rows, 2 columns - row-major input, column-major storage)
  // For WGSL mat2x3f
  (
    $m00:expr, $m01:expr;
    $m10:expr, $m11:expr;
    $m20:expr, $m21:expr $(;)?
  ) => {
    $crate::math::Mat3x2f::from_cols(
      $crate::math::Vec3::new($m00, $m10, $m20),
      $crate::math::Vec3::new($m01, $m11, $m21),
    )
  };
  // 3x3 matrix (row-major input, column-major storage)
  (
    $m00:expr, $m01:expr, $m02:expr;
    $m10:expr, $m11:expr, $m12:expr;
    $m20:expr, $m21:expr, $m22:expr $(;)?
  ) => {
    $crate::math::Mat3f::from_cols(
      $crate::math::Vec3::new($m00, $m10, $m20),
      $crate::math::Vec3::new($m01, $m11, $m21),
      $crate::math::Vec3::new($m02, $m12, $m22),
    )
  };
  // 2x3 matrix (2 rows, 3 columns - row-major input, column-major storage)
  // For WGSL mat3x2f
  (
    $m00:expr, $m01:expr, $m02:expr;
    $m10:expr, $m11:expr, $m12:expr $(;)?
  ) => {
    $crate::math::Mat2x3f::from_cols(
      $crate::math::Vec2::new($m00, $m10),
      $crate::math::Vec2::new($m01, $m11),
      $crate::math::Vec2::new($m02, $m12),
    )
  };
  // 3x4 matrix (3 rows, 4 columns - row-major input, column-major storage)
  (
    $m00:expr, $m01:expr, $m02:expr, $m03:expr;
    $m10:expr, $m11:expr, $m12:expr, $m13:expr;
    $m20:expr, $m21:expr, $m22:expr, $m23:expr $(;)?
  ) => {
    $crate::math::Mat3x4f::from_cols(
      $crate::math::Vec4::new($m00, $m10, $m20, 0.0),
      $crate::math::Vec4::new($m01, $m11, $m21, 0.0),
      $crate::math::Vec4::new($m02, $m12, $m22, 0.0),
      $crate::math::Vec4::new($m03, $m13, $m23, 1.0),
    )
  };
  // 4x4 matrix (row-major input, column-major storage)
  (
    $m00:expr, $m01:expr, $m02:expr, $m03:expr;
    $m10:expr, $m11:expr, $m12:expr, $m13:expr;
    $m20:expr, $m21:expr, $m22:expr, $m23:expr;
    $m30:expr, $m31:expr, $m32:expr, $m33:expr $(;)?
  ) => {
    $crate::math::Mat4::from_cols(
      $crate::math::Vec4::new($m00, $m10, $m20, $m30),
      $crate::math::Vec4::new($m01, $m11, $m21, $m31),
      $crate::math::Vec4::new($m02, $m12, $m22, $m32),
      $crate::math::Vec4::new($m03, $m13, $m23, $m33),
    )
  };
}
