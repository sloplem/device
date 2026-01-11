use super::*;

// ToAffine is now implemented directly on Mat3f and via Mat4Ext for Mat4f
// This module is kept for tests

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn mat3f() {
    assert_eq!(
      matrix!(
        0.0, 1.0, 2.0;
        3.0, 4.0, 5.0;
        6.0, 7.0, 8.0;
      )
      .to_affine(),
      matrix!(
        0.0, 1.0, 2.0;
        3.0, 4.0, 5.0;
      ),
    );
  }

  #[test]
  fn mat4f() {
    assert_eq!(
      Mat4Ext::to_affine(matrix!(
         0.0,  1.0,  2.0,  3.0;
         4.0,  5.0,  6.0,  7.0;
         8.0,  9.0, 10.0, 11.0;
        12.0, 13.0, 14.0, 15.0;
      )),
      matrix!(
         0.0,  1.0,  2.0,  3.0;
         4.0,  5.0,  6.0,  7.0;
         8.0,  9.0, 10.0, 11.0;
      )
    );
  }
}
