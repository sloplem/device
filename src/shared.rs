use super::*;

pub(crate) trait Shared {
  const ALIGNMENT: Alignment;
  const SIZE: usize;

  fn slot(i: &mut usize) -> usize {
    let start = Self::ALIGNMENT.pad(*i);
    *i = start + Self::SIZE;
    start
  }

  fn write(&self, buffer: &mut [u8], i: &mut usize, alignment: &mut Alignment) {
    *alignment = alignment.max(Self::ALIGNMENT);
    let start = Self::slot(i);
    self.write_aligned(&mut buffer[start..*i]);
  }

  fn write_aligned(&self, buffer: &mut [u8]);
}

impl Shared for bool {
  const ALIGNMENT: Alignment = u32::ALIGNMENT;
  const SIZE: usize = u32::SIZE;

  fn write_aligned(&self, buffer: &mut [u8]) {
    u32::from(*self).write_aligned(buffer);
  }
}

impl Shared for f32 {
  const ALIGNMENT: Alignment = Alignment::new(4);
  const SIZE: usize = 4;

  fn write_aligned(&self, buffer: &mut [u8]) {
    buffer.copy_from_slice(&self.to_le_bytes());
  }
}

impl Shared for u32 {
  const ALIGNMENT: Alignment = Alignment::new(4);
  const SIZE: usize = 4;

  fn write_aligned(&self, buffer: &mut [u8]) {
    buffer.copy_from_slice(&self.to_le_bytes());
  }
}

impl Shared for BlendMode {
  const ALIGNMENT: Alignment = u32::ALIGNMENT;
  const SIZE: usize = u32::SIZE;

  fn write_aligned(&self, buffer: &mut [u8]) {
    self.number().write_aligned(buffer);
  }
}

impl Shared for Mat3f {
  const ALIGNMENT: Alignment = Alignment::new(16);
  const SIZE: usize = 48;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (column, buffer) in self.cols.iter().zip(buffer.chunks_mut(f32::SIZE * 4)) {
      for (i, scalar) in column.to_array().iter().enumerate() {
        let start = i * f32::SIZE;
        buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
      }
    }
  }
}

impl Shared for Mat3x2f {
  const ALIGNMENT: Alignment = Alignment::new(16);
  const SIZE: usize = 32;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (column, buffer) in self.cols.iter().zip(buffer.chunks_mut(f32::SIZE * 4)) {
      for (i, scalar) in column.to_array().iter().enumerate() {
        let start = i * f32::SIZE;
        buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
      }
    }
  }
}

impl Shared for Mat2x3f {
  const ALIGNMENT: Alignment = Alignment::new(8);
  const SIZE: usize = 24;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (column, buffer) in self.cols.iter().zip(buffer.chunks_mut(f32::SIZE * 2)) {
      for (i, scalar) in column.to_array().iter().enumerate() {
        let start = i * f32::SIZE;
        buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
      }
    }
  }
}

impl Shared for Mat4f {
  const ALIGNMENT: Alignment = Alignment::new(16);
  const SIZE: usize = 64;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (i, scalar) in self.to_cols_array().iter().enumerate() {
      let start = i * f32::SIZE;
      buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
    }
  }
}

impl Shared for Mat3x4f {
  const ALIGNMENT: Alignment = Alignment::new(16);
  const SIZE: usize = 64;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (column, buffer) in self.cols.iter().zip(buffer.chunks_mut(f32::SIZE * 4)) {
      for (i, scalar) in column.to_array().iter().enumerate() {
        let start = i * f32::SIZE;
        buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
      }
    }
  }
}

impl Shared for Vec2f {
  const ALIGNMENT: Alignment = Alignment::new(8);
  const SIZE: usize = 8;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (i, scalar) in self.to_array().iter().enumerate() {
      let start = i * f32::SIZE;
      buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
    }
  }
}

impl Shared for Vec4f {
  const ALIGNMENT: Alignment = Alignment::new(16);
  const SIZE: usize = 16;

  fn write_aligned(&self, buffer: &mut [u8]) {
    for (i, scalar) in self.to_array().iter().enumerate() {
      let start = i * f32::SIZE;
      buffer[start..start + f32::SIZE].copy_from_slice(&scalar.to_le_bytes());
    }
  }
}
