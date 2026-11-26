//! Exact immutable geometry copied from a live native shape for query-only worlds.
use crate::{Body, Error, Result, Shape, ShapeDef, ShapeType, Vec3};
use box3d_sys as sys;
use std::{
    alloc::{Layout, alloc, dealloc},
    ptr::NonNull,
    sync::Arc,
};

/// A byte-limit refusal distinguished from an existing geometry/export error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryGeometryExportError {
    /// The native-layout copy payload (or inline geometry metric) exceeds the limit.
    CapacityExceeded,
    Geometry(Error),
}

impl QueryGeometryExportError {
    pub(crate) fn legacy(self) -> Error {
        match self {
            Self::CapacityExceeded => Error::InvalidInput,
            Self::Geometry(error) => error,
        }
    }
}

/// An owned, aligned copy. No source-world pointers escape export.
struct GeometryBytes {
    ptr: NonNull<u8>,
    layout: Layout,
}
impl std::fmt::Debug for GeometryBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeometryBytes")
            .field("bytes", &self.layout.size())
            .finish()
    }
}
// The allocation is immutable after compound pointer fixup, before publication.
unsafe impl Send for GeometryBytes {}
unsafe impl Sync for GeometryBytes {}
impl Drop for GeometryBytes {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}
impl GeometryBytes {
    #[cfg(test)]
    unsafe fn copy<T>(source: *const T, bytes: i32, limit: usize) -> Result<Self> {
        unsafe { Self::copy_limited(source, bytes, limit) }
            .map_err(QueryGeometryExportError::legacy)
    }

    unsafe fn copy_limited<T>(
        source: *const T,
        bytes: i32,
        limit: usize,
    ) -> std::result::Result<Self, QueryGeometryExportError> {
        unsafe { Self::copy_with_allocator(source, bytes, limit, |layout| alloc(layout)) }
    }

    // The allocator seam permits deterministic null-allocation checks without
    // changing a process-wide allocator. Successful allocations must use `alloc`.
    unsafe fn copy_with_allocator<T>(
        source: *const T,
        bytes: i32,
        limit: usize,
        allocate: impl FnOnce(Layout) -> *mut u8,
    ) -> std::result::Result<Self, QueryGeometryExportError> {
        use QueryGeometryExportError::{CapacityExceeded, Geometry};
        let bytes = usize::try_from(bytes).map_err(|_| Geometry(Error::InvalidInput))?;
        if source.is_null() || bytes < std::mem::size_of::<T>() {
            return Err(Geometry(Error::InvalidInput));
        }
        let layout =
            Layout::from_size_align(bytes, 64).map_err(|_| Geometry(Error::InvalidInput))?;
        if bytes > limit {
            return Err(CapacityExceeded);
        }
        let ptr = NonNull::new(allocate(layout)).ok_or(Geometry(Error::Null))?;
        unsafe {
            std::ptr::copy_nonoverlapping(source.cast::<u8>(), ptr.as_ptr(), bytes);
        }
        Ok(Self { ptr, layout })
    }
}

/// Trusted native geometry, not a decoder for external bytes. Clones share an immutable copy.
#[derive(Clone, Debug)]
pub struct QueryGeometry {
    kind: ShapeType,
    bytes: Option<Arc<GeometryBytes>>,
    sphere: sys::b3Sphere,
    capsule: sys::b3Capsule,
    scale: Vec3,
}
impl QueryGeometry {
    pub fn shape_type(&self) -> ShapeType {
        self.kind
    }

    /// Copy the body-local capsule when this geometry represents a capsule.
    pub fn capsule(&self) -> Option<crate::Capsule> {
        (self.kind == ShapeType::Capsule).then(|| self.capsule.into())
    }
    pub fn byte_count(&self) -> usize {
        self.bytes
            .as_ref()
            .map_or(std::mem::size_of::<Self>(), |bytes| bytes.layout.size())
    }

    /// # Safety
    /// Retain this geometry until the returned shape and its native world have been destroyed.
    /// Mesh, height-field and compound shapes borrow the immutable allocation.
    pub unsafe fn create_shape<'a>(&self, body: &Body<'a>, def: ShapeDef) -> Shape<'a> {
        let mut def = crate::shape::raw_shape_def(def);
        let ptr = self
            .bytes
            .as_ref()
            .map_or(std::ptr::null(), |bytes| bytes.ptr.as_ptr().cast_const());
        let raw = unsafe {
            match self.kind {
                ShapeType::Sphere => sys::b3CreateSphereShape(body.raw(), &mut def, &self.sphere),
                ShapeType::Capsule => {
                    sys::b3CreateCapsuleShape(body.raw(), &mut def, &self.capsule)
                }
                ShapeType::Hull => sys::b3CreateHullShape(body.raw(), &mut def, ptr.cast()),
                ShapeType::Mesh => {
                    sys::b3CreateMeshShape(body.raw(), &mut def, ptr.cast(), self.scale.into())
                }
                ShapeType::HeightField => {
                    sys::b3CreateHeightFieldShape(body.raw(), &mut def, ptr.cast())
                }
                ShapeType::Compound => sys::b3CreateCompoundShape(body.raw(), &mut def, ptr.cast()),
            }
        };
        Shape::from_raw(raw)
    }
}

pub(crate) fn export(raw: sys::b3ShapeId, limit: usize) -> Result<QueryGeometry> {
    export_limited(raw, limit).map_err(QueryGeometryExportError::legacy)
}

pub(crate) fn export_limited(
    raw: sys::b3ShapeId,
    limit: usize,
) -> std::result::Result<QueryGeometry, QueryGeometryExportError> {
    use QueryGeometryExportError::{CapacityExceeded, Geometry};
    let kind: ShapeType = unsafe { sys::b3Shape_GetType(raw) }.into();
    let mut result = QueryGeometry {
        kind,
        bytes: None,
        sphere: Default::default(),
        capsule: Default::default(),
        scale: Vec3::new(1.0, 1.0, 1.0),
    };
    unsafe {
        let bytes = match kind {
            ShapeType::Sphere => {
                result.sphere = sys::b3Shape_GetSphere(raw);
                None
            }
            ShapeType::Capsule => {
                result.capsule = sys::b3Shape_GetCapsule(raw);
                None
            }
            ShapeType::Hull => {
                let data = sys::b3Shape_GetHull(raw);
                if data.is_null() {
                    return Err(Geometry(Error::Null));
                }
                Some(GeometryBytes::copy_limited(data, (*data).byteCount, limit)?)
            }
            ShapeType::Mesh => {
                let mesh = sys::b3Shape_GetMesh(raw);
                if mesh.data.is_null() {
                    return Err(Geometry(Error::Null));
                }
                result.scale = mesh.scale.into();
                Some(GeometryBytes::copy_limited(
                    mesh.data,
                    (*mesh.data).byteCount,
                    limit,
                )?)
            }
            ShapeType::HeightField => {
                let data = sys::b3Shape_GetHeightField(raw);
                if data.is_null() {
                    return Err(Geometry(Error::Null));
                }
                Some(GeometryBytes::copy_limited(data, (*data).byteCount, limit)?)
            }
            ShapeType::Compound => {
                let data = sys::b3Shape_GetCompound(raw);
                if data.is_null() {
                    return Err(Geometry(Error::Null));
                }
                Some(copy_compound_limited(data, (*data).byteCount, limit)?)
            }
        };
        result.bytes = bytes.map(Arc::new);
    }
    if result.byte_count() > limit {
        return Err(CapacityExceeded);
    }
    Ok(result)
}

// Keep native conversion checks after the bounded copy, matching legacy export.
unsafe fn copy_compound_limited(
    data: *const sys::b3CompoundData,
    bytes: i32,
    limit: usize,
) -> std::result::Result<GeometryBytes, QueryGeometryExportError> {
    let copy = unsafe { GeometryBytes::copy_limited(data, bytes, limit)? };
    // Only the owned copy is fixed up. Never rewrite the source allocation.
    if unsafe { sys::b3ConvertBytesToCompound(copy.ptr.as_ptr(), bytes) }.is_null() {
        return Err(QueryGeometryExportError::Geometry(Error::InvalidInput));
    }
    Ok(copy)
}

#[cfg(test)]
mod export_tests {
    use super::*;
    use QueryGeometryExportError::{CapacityExceeded, Geometry};
    use std::mem::size_of;

    #[test]
    fn limited_export_covers_all_native_geometry_kinds_and_legacy_mapping() {
        let mesh = crate::Mesh::from_triangles(
            &[
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
            &[0, 2, 1],
        )
        .unwrap();
        let heights =
            crate::HeightField::new(&[0.0, 0.25, 0.5, 0.0], 2, 2, Vec3::new(1.0, 1.0, 1.0))
                .unwrap();
        let compound = crate::Compound::new(&[crate::CompoundPart::Sphere {
            center: Vec3::ZERO,
            radius: 0.5,
            material: crate::SurfaceMaterial::default(),
        }])
        .unwrap();
        let world = crate::World::new(Vec3::ZERO);
        let body = world.create_body(crate::BodyDef::default());
        let scale = Vec3::new(2.0, 3.0, 4.0);
        let shapes = [
            (
                ShapeType::Sphere,
                body.create_sphere(Vec3::ZERO, 0.5, ShapeDef::default()),
            ),
            (
                ShapeType::Capsule,
                body.create_capsule(
                    Vec3::ZERO,
                    Vec3::new(0.0, 1.0, 0.0),
                    0.5,
                    ShapeDef::default(),
                ),
            ),
            (
                ShapeType::Hull,
                body.create_box(Vec3::new(0.5, 0.5, 0.5), ShapeDef::default()),
            ),
            (
                ShapeType::Mesh,
                body.create_mesh(&mesh, scale, ShapeDef::default()),
            ),
            (
                ShapeType::HeightField,
                body.create_height_field(&heights, ShapeDef::default()),
            ),
            (
                ShapeType::Compound,
                body.create_compound(&compound, ShapeDef::default()),
            ),
        ];
        for (kind, shape) in shapes {
            let id = shape.id();
            let legacy = id.export_query_geometry(usize::MAX).unwrap();
            let metric = legacy.byte_count();
            assert!(metric > 0);
            if kind == ShapeType::Capsule {
                assert_eq!(
                    legacy.capsule(),
                    Some(crate::Capsule::new(
                        Vec3::ZERO,
                        Vec3::new(0.0, 1.0, 0.0),
                        0.5,
                    ))
                );
            } else {
                assert_eq!(legacy.capsule(), None);
            }
            if matches!(kind, ShapeType::Sphere | ShapeType::Capsule) {
                assert_eq!(metric, size_of::<QueryGeometry>());
                assert!(legacy.bytes.is_none());
            }
            let expected = legacy.canonical_bytes(usize::MAX).unwrap();
            let limited = id.export_query_geometry_limited(metric).unwrap();
            assert_eq!(limited.shape_type(), kind);
            assert_eq!(limited.byte_count(), metric);
            assert_eq!(limited.canonical_bytes(usize::MAX).unwrap(), expected);
            if kind == ShapeType::Mesh {
                assert_eq!(limited.scale, scale);
            }
            for limit in [0, metric - 1] {
                assert_eq!(
                    id.export_query_geometry_limited(limit).unwrap_err(),
                    CapacityExceeded
                );
                assert_eq!(
                    id.export_query_geometry(limit).unwrap_err(),
                    Error::InvalidInput
                );
            }
            // A second export checks the live source after both success/refusal paths.
            let after = id.export_query_geometry(metric).unwrap();
            assert_eq!(after.canonical_bytes(usize::MAX).unwrap(), expected);
            drop(shape);
            assert_eq!(limited.canonical_bytes(usize::MAX).unwrap(), expected);
        }
    }

    #[test]
    fn limited_copy_rejects_bad_metadata_before_capacity_or_allocation() {
        let source = [0_u64; 2];
        let cases = [
            (&source as *const [u64; 2], -1),
            (&source as *const [u64; 2], 0),
            (&source as *const [u64; 2], 8),
            (std::ptr::null(), size_of::<[u64; 2]>() as i32),
        ];
        for (pointer, bytes) in cases {
            let error = unsafe {
                GeometryBytes::copy_with_allocator(pointer, bytes, 0, |_| {
                    panic!("malformed metadata reached allocation")
                })
            }
            .unwrap_err();
            assert_eq!(error, Geometry(Error::InvalidInput));
            assert_eq!(error.legacy(), Error::InvalidInput);
        }
        // The declared larger size is never copied or allocated on these refusals.
        for bytes in [size_of::<[u64; 2]>() as i32, i32::MAX] {
            let error = unsafe {
                GeometryBytes::copy_with_allocator(&source, bytes, 0, |_| {
                    panic!("over-limit copy reached allocation")
                })
            }
            .unwrap_err();
            assert_eq!(error, CapacityExceeded);
        }
    }

    #[test]
    fn limited_copy_keeps_allocator_null_distinct_from_capacity() {
        let source = [0_u64; 2];
        let bytes = size_of::<[u64; 2]>();
        let error = unsafe {
            GeometryBytes::copy_with_allocator(&source, bytes as i32, bytes, |layout| {
                assert_eq!(layout.size(), bytes);
                assert_eq!(layout.align(), 64);
                std::ptr::null_mut()
            })
        }
        .unwrap_err();
        assert_eq!(error, Geometry(Error::Null));
        assert_eq!(error.legacy(), Error::Null);
    }

    #[test]
    fn limited_compound_copy_preserves_conversion_failure_and_source() {
        // A complete header with an unsupported version fails before native fixup
        // writes any pointer. No malformed fixture is installed in a native world.
        let source = sys::b3CompoundData::default();
        let bytes = size_of::<sys::b3CompoundData>();
        assert_eq!(
            unsafe { copy_compound_limited(&source, bytes as i32, bytes - 1) }.unwrap_err(),
            CapacityExceeded
        );
        let error = unsafe { copy_compound_limited(&source, bytes as i32, bytes) }.unwrap_err();
        assert_eq!(error, Geometry(Error::InvalidInput));
        assert_eq!(error.legacy(), Error::InvalidInput);
        assert_eq!(source.version, 0);
        assert!(source.tree.nodes.is_null());
    }

    #[test]
    fn limited_export_preserves_invalid_handle_classification() {
        let id = crate::ShapeId::from_bits(0);
        assert_eq!(
            id.export_query_geometry_limited(0).unwrap_err(),
            Geometry(Error::InvalidInput)
        );
        assert_eq!(
            id.export_query_geometry(0).unwrap_err(),
            Error::InvalidInput
        );
    }
}

impl crate::World {
    /// Enumerate native bodies, including external and disabled registrations, without stepping.
    pub fn body_ids(&self, max_bodies: usize) -> Result<Vec<crate::BodyId>> {
        let count = unsafe { sys::b3World_GetBodies(self.raw(), std::ptr::null_mut(), 0) };
        let count = usize::try_from(count).map_err(|_| Error::InvalidInput)?;
        if count > max_bodies || count > i32::MAX as usize {
            return Err(Error::InvalidInput);
        }
        let mut ids = vec![sys::b3BodyId::default(); count];
        let actual = unsafe { sys::b3World_GetBodies(self.raw(), ids.as_mut_ptr(), count as i32) };
        if actual != count as i32 {
            return Err(Error::InvalidInput);
        }
        Ok(ids.into_iter().map(crate::BodyId::from_raw).collect())
    }
}

/// A checked view into the immutable native allocation. Offsets and compound
/// references are resolved against the owned allocation, never dereferenced first.
#[derive(Clone, Copy)]
struct GeometryView<'a> {
    storage: &'a GeometryBytes,
    start: usize,
    end: usize,
}
impl<'a> GeometryView<'a> {
    fn root(storage: &'a GeometryBytes) -> Self {
        Self {
            storage,
            start: 0,
            end: storage.layout.size(),
        }
    }
    fn read<T: Copy>(self) -> Result<T> {
        if std::mem::size_of::<T>() > self.end - self.start {
            return Err(Error::InvalidInput);
        }
        // Native structs may contain padding. Read fields, never encode object bytes.
        Ok(unsafe {
            self.storage
                .ptr
                .as_ptr()
                .add(self.start)
                .cast::<T>()
                .read_unaligned()
        })
    }
    fn sized(self, bytes: i32, header: usize) -> Result<Self> {
        let bytes = usize::try_from(bytes).map_err(|_| Error::InvalidInput)?;
        if bytes < header || bytes > self.end - self.start {
            return Err(Error::InvalidInput);
        }
        Ok(Self {
            end: self.start + bytes,
            ..self
        })
    }
    fn offset(self, offset: u32, header: usize) -> Result<Self> {
        let offset = offset as usize;
        if offset < header || offset >= self.end - self.start {
            return Err(Error::InvalidInput);
        }
        Ok(Self {
            start: self.start + offset,
            ..self
        })
    }
    fn array<T>(self, offset: i32, count: usize, header: usize) -> Result<&'a [T]> {
        let offset = usize::try_from(offset).map_err(|_| Error::InvalidInput)?;
        // Native empty compound arrays use either zero or their packed cursor,
        // including the allocation end. Validate nonzero cursors even when empty.
        if count == 0 && offset == 0 {
            return Ok(&[]);
        }
        let size = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(Error::InvalidInput)?;
        let start = self.start.checked_add(offset).ok_or(Error::InvalidInput)?;
        let end = start.checked_add(size).ok_or(Error::InvalidInput)?;
        if offset < header || end > self.end || size > isize::MAX as usize {
            return Err(Error::InvalidInput);
        }
        let ptr = unsafe { self.storage.ptr.as_ptr().add(start).cast::<T>() };
        if (ptr as usize) % std::mem::align_of::<T>() != 0 {
            return Err(Error::InvalidInput);
        }
        if count == 0 {
            return Ok(&[]);
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, count) })
    }
}

// Private serialized instance layout from native src/compound.c, gated below
// by its exact compound version. Public b3CompoundHull/Mesh contain resolved
// pointers and are NOT the array element layout in b3CompoundData.
#[repr(C)]
#[derive(Clone, Copy)]
struct CompoundHullInstance {
    transform: sys::b3Transform,
    hull_offset: u32,
    material_index: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CompoundMeshInstance {
    transform: sys::b3Transform,
    scale: sys::b3Vec3,
    mesh_offset: u32,
    material_indices: [u32; 4],
}

struct GeometryEncoder {
    bytes: Vec<u8>,
    limit: usize,
}
impl GeometryEncoder {
    fn space(&self, count: usize, width: usize) -> Result<()> {
        let additional = count.checked_mul(width).ok_or(Error::InvalidInput)?;
        if additional > self.limit.saturating_sub(self.bytes.len()) {
            return Err(Error::InvalidInput);
        }
        Ok(())
    }
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.space(bytes.len(), 1)?;
        let needed = self.bytes.len() + bytes.len();
        if needed > self.bytes.capacity() {
            let target = needed.max(self.bytes.capacity().saturating_mul(2).min(self.limit));
            self.bytes
                .try_reserve_exact(target - self.bytes.len())
                .map_err(|_| Error::Null)?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
    fn u8(&mut self, value: u8) -> Result<()> {
        self.put(&[value])
    }
    fn u32(&mut self, value: u32) -> Result<()> {
        self.put(&value.to_le_bytes())
    }
    fn count(&mut self, value: i32) -> Result<usize> {
        let count = usize::try_from(value).map_err(|_| Error::InvalidInput)?;
        self.u32(value as u32)?;
        Ok(count)
    }
    fn f32(&mut self, value: f32) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::InvalidInput);
        }
        self.u32(if value == 0.0 { 0 } else { value.to_bits() })
    }
    fn vec3(&mut self, value: sys::b3Vec3) -> Result<()> {
        self.f32(value.x)?;
        self.f32(value.y)?;
        self.f32(value.z)
    }
    fn positive_scale(&mut self, value: sys::b3Vec3) -> Result<()> {
        if value.x <= 0.0 || value.y <= 0.0 || value.z <= 0.0 {
            return Err(Error::InvalidInput);
        }
        self.vec3(value)
    }
    fn mesh_scale(&mut self, value: sys::b3Vec3) -> Result<()> {
        if value.x == 0.0 || value.y == 0.0 || value.z == 0.0 {
            return Err(Error::InvalidInput);
        }
        self.vec3(value)
    }
    fn radius(&mut self, value: f32) -> Result<()> {
        if value < 0.0 {
            return Err(Error::InvalidInput);
        }
        self.f32(value)
    }
    fn sphere(&mut self, value: sys::b3Sphere) -> Result<()> {
        self.vec3(value.center)?;
        self.radius(value.radius)
    }
    fn capsule(&mut self, value: sys::b3Capsule) -> Result<()> {
        self.vec3(value.center1)?;
        self.vec3(value.center2)?;
        self.radius(value.radius)
    }
    fn transform(&mut self, value: sys::b3Transform) -> Result<()> {
        self.vec3(value.p)?;
        self.vec3(value.q.v)?;
        self.f32(value.q.s)
    }
    fn material(&mut self, value: sys::b3SurfaceMaterial) -> Result<()> {
        self.f32(value.friction)?;
        self.f32(value.restitution)?;
        self.f32(value.rollingResistance)?;
        self.vec3(value.tangentVelocity)?;
        self.put(&value.userMaterialId.to_le_bytes())?;
        // customColor is debug rendering metadata, not collision semantics.
        Ok(())
    }
    fn index(&mut self, value: i32, count: usize) -> Result<()> {
        if value < 0 || value as usize >= count {
            return Err(Error::InvalidInput);
        }
        self.u32(value as u32)
    }
    fn hull(&mut self, view: GeometryView<'_>) -> Result<()> {
        let data: sys::b3HullData = view.read()?;
        if data.version != 0x9D4716CE3793900E {
            return Err(Error::InvalidInput);
        }
        let header = std::mem::size_of::<sys::b3HullData>();
        let view = view.sized(data.byteCount, header)?;
        let vertices = self.count(data.vertexCount)?;
        let edges = self.count(data.edgeCount)?;
        let faces = self.count(data.faceCount)?;
        if vertices == 0 || vertices > 256 || edges == 0 || edges > 256 || faces == 0 || faces > 256
        {
            return Err(Error::InvalidInput);
        }
        self.space(vertices, 13)?;
        self.space(edges, 4)?;
        self.space(faces, 17)?;
        for vertex in view.array::<sys::b3HullVertex>(data.vertexOffset, vertices, header)? {
            if vertex.edge as usize >= edges {
                return Err(Error::InvalidInput);
            }
            self.u8(vertex.edge)?;
        }
        for point in view.array::<sys::b3Vec3>(data.pointOffset, vertices, header)? {
            self.vec3(*point)?;
        }
        for edge in view.array::<sys::b3HullHalfEdge>(data.edgeOffset, edges, header)? {
            if edge.next as usize >= edges
                || edge.twin as usize >= edges
                || edge.origin as usize >= vertices
                || edge.face as usize >= faces
            {
                return Err(Error::InvalidInput);
            }
            self.put(&[edge.next, edge.twin, edge.origin, edge.face])?;
        }
        for face in view.array::<sys::b3HullFace>(data.faceOffset, faces, header)? {
            if face.edge as usize >= edges {
                return Err(Error::InvalidInput);
            }
            self.u8(face.edge)?;
        }
        for plane in view.array::<sys::b3Plane>(data.planeOffset, faces, header)? {
            self.vec3(plane.normal)?;
            self.f32(plane.offset)?;
        }
        Ok(())
    }
    fn mesh(&mut self, view: GeometryView<'_>, scale: sys::b3Vec3) -> Result<()> {
        self.mesh_scale(scale)?;
        let data: sys::b3MeshData = view.read()?;
        if data.version != 0xABD11AB62A6E886D {
            return Err(Error::InvalidInput);
        }
        let header = std::mem::size_of::<sys::b3MeshData>();
        let view = view.sized(data.byteCount, header)?;
        let vertices = self.count(data.vertexCount)?;
        let triangles = self.count(data.triangleCount)?;
        let materials = self.count(data.materialCount)?;
        if vertices < 3 || triangles == 0 || materials == 0 || materials > 256 {
            return Err(Error::InvalidInput);
        }
        self.space(vertices, 12)?;
        self.space(triangles, 14)?;
        for point in view.array::<sys::b3Vec3>(data.vertexOffset, vertices, header)? {
            self.vec3(*point)?;
        }
        for triangle in view.array::<sys::b3MeshTriangle>(data.triangleOffset, triangles, header)? {
            self.index(triangle.index1, vertices)?;
            self.index(triangle.index2, vertices)?;
            self.index(triangle.index3, vertices)?;
        }
        for index in view.array::<u8>(data.materialOffset, triangles, header)? {
            if *index as usize >= materials {
                return Err(Error::InvalidInput);
            }
            self.u8(*index)?;
        }
        for flags in view.array::<u8>(data.flagsOffset, triangles, header)? {
            if flags & !0x77 != 0 {
                return Err(Error::InvalidInput);
            }
            self.u8(*flags)?;
        }
        Ok(())
    }
    fn height_field(&mut self, view: GeometryView<'_>) -> Result<()> {
        // Validate the object representation before reading a struct containing
        // Rust bool. Reading an invalid bool through read_unaligned is already UB.
        let winding_offset = std::mem::offset_of!(sys::b3HeightFieldData, clockwise);
        let winding = view.array::<u8>(winding_offset as i32, 1, 0)?[0];
        if winding > 1 {
            return Err(Error::InvalidInput);
        }
        let data: sys::b3HeightFieldData = view.read()?;
        if data.version != 0x8B18CBD138A6BC84 {
            return Err(Error::InvalidInput);
        }
        let header = std::mem::size_of::<sys::b3HeightFieldData>();
        let view = view.sized(data.byteCount, header)?;
        let columns = self.count(data.columnCount)?;
        let rows = self.count(data.rowCount)?;
        if columns < 2 || rows < 2 || data.minHeight > data.maxHeight || data.heightScale < 0.0 {
            return Err(Error::InvalidInput);
        }
        self.f32(data.minHeight)?;
        self.f32(data.maxHeight)?;
        self.f32(data.heightScale)?;
        self.positive_scale(data.scale)?;
        self.u8(u8::from(data.clockwise))?;
        let heights = columns.checked_mul(rows).ok_or(Error::InvalidInput)?;
        let cells = (columns - 1)
            .checked_mul(rows - 1)
            .ok_or(Error::InvalidInput)?;
        let triangles = cells.checked_mul(2).ok_or(Error::InvalidInput)?;
        self.space(heights, 2)?;
        self.space(cells, 3)?;
        for height in view.array::<u16>(data.heightsOffset, heights, header)? {
            self.put(&height.to_le_bytes())?;
        }
        // 0xff is a hole, not an ordinary material index.
        for material in view.array::<u8>(data.materialOffset, cells, header)? {
            self.u8(*material)?;
        }
        for flags in view.array::<u8>(data.flagsOffset, triangles, header)? {
            if flags & !0x77 != 0 {
                return Err(Error::InvalidInput);
            }
            self.u8(*flags)?;
        }
        Ok(())
    }
    fn compound(&mut self, view: GeometryView<'_>) -> Result<()> {
        let data: sys::b3CompoundData = view.read()?;
        let version =
            0x830778DB07086EB4u64 ^ 0x93EDAF889FD30B4A ^ 0xABD11AB62A6E886D ^ 0x9D4716CE3793900E;
        if data.version != version {
            return Err(Error::InvalidInput);
        }
        let header = std::mem::size_of::<sys::b3CompoundData>();
        let view = view.sized(data.byteCount, header)?;
        let materials = self.count(data.materialCount)?;
        self.space(materials, 32)?;
        for material in
            view.array::<sys::b3SurfaceMaterial>(data.materialOffset, materials, header)?
        {
            self.material(*material)?;
        }
        let capsules = self.count(data.capsuleCount)?;
        self.space(capsules, 32)?;
        for part in view.array::<sys::b3CompoundCapsule>(data.capsuleOffset, capsules, header)? {
            self.capsule(part.capsule)?;
            self.index(part.materialIndex, materials)?;
        }
        let hulls = self.count(data.hullCount)?;
        self.space(hulls, 44)?;
        for part in view.array::<CompoundHullInstance>(data.hullOffset, hulls, header)? {
            self.transform(part.transform)?;
            self.index(
                i32::try_from(part.material_index).map_err(|_| Error::InvalidInput)?,
                materials,
            )?;
            self.hull(view.offset(part.hull_offset, header)?)?;
        }
        let meshes = self.count(data.meshCount)?;
        self.space(meshes, 44)?;
        for part in view.array::<CompoundMeshInstance>(data.meshOffset, meshes, header)? {
            self.transform(part.transform)?;
            for index in part.material_indices {
                self.index(
                    i32::try_from(index).map_err(|_| Error::InvalidInput)?,
                    materials,
                )?;
            }
            self.mesh(view.offset(part.mesh_offset, header)?, part.scale)?;
        }
        let spheres = self.count(data.sphereCount)?;
        self.space(spheres, 20)?;
        for part in view.array::<sys::b3CompoundSphere>(data.sphereOffset, spheres, header)? {
            self.sphere(part.sphere)?;
            self.index(part.materialIndex, materials)?;
        }
        if capsules == 0 && hulls == 0 && meshes == 0 && spheres == 0 {
            return Err(Error::InvalidInput);
        }
        Ok(())
    }
}

impl QueryGeometry {
    /// Versioned, field-wise little-endian query geometry. Native caches, layout,
    /// padding, debug colors and addresses are excluded. Array order is retained.
    /// Both the owned input and encoded output must fit `limit`. Nonfinite floats,
    /// unknown native versions, invalid indices and out-of-range offsets fail.
    /// The surrounding registration must fingerprint its filters/local transform
    /// and shape-level material properties separately.
    pub fn canonical_bytes(&self, limit: usize) -> Result<Vec<u8>> {
        if self.byte_count() > limit {
            return Err(Error::InvalidInput);
        }
        let mut encoder = GeometryEncoder {
            bytes: Vec::new(),
            limit,
        };
        encoder.put(b"box3d-query-geometry\0")?;
        encoder.put(&1u16.to_le_bytes())?;
        match self.kind {
            ShapeType::Sphere => {
                encoder.u8(0)?;
                encoder.sphere(self.sphere)?;
            }
            ShapeType::Capsule => {
                encoder.u8(1)?;
                encoder.capsule(self.capsule)?;
            }
            kind => {
                let storage = self.bytes.as_deref().ok_or(Error::InvalidInput)?;
                let view = GeometryView::root(storage);
                match kind {
                    ShapeType::Hull => {
                        encoder.u8(2)?;
                        encoder.hull(view)?;
                    }
                    ShapeType::Mesh => {
                        encoder.u8(3)?;
                        encoder.mesh(view, self.scale.into())?;
                    }
                    ShapeType::HeightField => {
                        encoder.u8(4)?;
                        encoder.height_field(view)?;
                    }
                    ShapeType::Compound => {
                        encoder.u8(5)?;
                        encoder.compound(view)?;
                    }
                    _ => return Err(Error::InvalidInput),
                }
            }
        }
        Ok(encoder.bytes)
    }
}

#[cfg(test)]
mod canonical_tests {
    use super::*;
    use std::mem::{offset_of, size_of};
    const LIMIT: usize = 64 * 1024;

    fn primitive(kind: ShapeType) -> QueryGeometry {
        QueryGeometry {
            kind,
            bytes: None,
            sphere: Default::default(),
            capsule: Default::default(),
            scale: Vec3::new(1.0, 1.0, 1.0),
        }
    }
    fn copied<T>(kind: ShapeType, source: &T) -> QueryGeometry {
        let mut geometry = primitive(kind);
        geometry.bytes = Some(Arc::new(unsafe {
            GeometryBytes::copy(source, size_of::<T>() as i32, LIMIT).unwrap()
        }));
        geometry
    }
    fn point(x: f32, y: f32, z: f32) -> sys::b3Vec3 {
        sys::b3Vec3 { x, y, z }
    }
    fn identity() -> sys::b3Transform {
        let mut transform = sys::b3Transform::default();
        transform.q.s = 1.0;
        transform
    }
    #[repr(C)]
    struct MeshFixture {
        header: sys::b3MeshData,
        points: [sys::b3Vec3; 3],
        triangle: sys::b3MeshTriangle,
        material: u8,
        flags: u8,
    }
    fn mesh_fixture() -> MeshFixture {
        let mut fixture = MeshFixture {
            header: Default::default(),
            points: [
                point(0.0, 0.0, 0.0),
                point(1.0, 0.0, 0.0),
                point(0.0, 1.0, 0.0),
            ],
            triangle: sys::b3MeshTriangle {
                index1: 0,
                index2: 1,
                index3: 2,
            },
            material: 0,
            flags: 0,
        };
        fixture.header.version = 0xABD11AB62A6E886D;
        fixture.header.byteCount = size_of::<MeshFixture>() as i32;
        fixture.header.vertexCount = 3;
        fixture.header.triangleCount = 1;
        fixture.header.materialCount = 2;
        fixture.header.vertexOffset = offset_of!(MeshFixture, points) as i32;
        fixture.header.triangleOffset = offset_of!(MeshFixture, triangle) as i32;
        fixture.header.materialOffset = offset_of!(MeshFixture, material) as i32;
        fixture.header.flagsOffset = offset_of!(MeshFixture, flags) as i32;
        fixture
    }
    #[repr(C)]
    struct HeightFixture {
        header: sys::b3HeightFieldData,
        heights: [u16; 4],
        material: u8,
        flags: [u8; 2],
    }
    fn height_fixture() -> HeightFixture {
        let mut fixture = HeightFixture {
            header: Default::default(),
            heights: [0, 1, 2, 3],
            material: 0,
            flags: [0, 0],
        };
        fixture.header.version = 0x8B18CBD138A6BC84;
        fixture.header.byteCount = size_of::<HeightFixture>() as i32;
        fixture.header.columnCount = 2;
        fixture.header.rowCount = 2;
        fixture.header.maxHeight = 3.0;
        fixture.header.heightScale = 1.0;
        fixture.header.scale = point(1.0, 1.0, 1.0);
        fixture.header.heightsOffset = offset_of!(HeightFixture, heights) as i32;
        fixture.header.materialOffset = offset_of!(HeightFixture, material) as i32;
        fixture.header.flagsOffset = offset_of!(HeightFixture, flags) as i32;
        fixture
    }
    #[repr(C)]
    struct CompoundFixture {
        header: sys::b3CompoundData,
        material: sys::b3SurfaceMaterial,
        capsule: sys::b3CompoundCapsule,
        hull: CompoundHullInstance,
        mesh: CompoundMeshInstance,
        sphere: sys::b3CompoundSphere,
        hull_data: sys::b3BoxHull,
        mesh_data: MeshFixture,
    }
    fn compound_fixture() -> CompoundFixture {
        let mut fixture = CompoundFixture {
            header: Default::default(),
            material: Default::default(),
            capsule: Default::default(),
            sphere: Default::default(),
            hull: CompoundHullInstance {
                transform: identity(),
                hull_offset: offset_of!(CompoundFixture, hull_data) as u32,
                material_index: 0,
            },
            mesh: CompoundMeshInstance {
                transform: identity(),
                scale: point(1.0, 1.0, 1.0),
                mesh_offset: offset_of!(CompoundFixture, mesh_data) as u32,
                material_indices: [0; 4],
            },
            hull_data: unsafe { sys::b3MakeBoxHull(1.0, 1.0, 1.0) },
            mesh_data: mesh_fixture(),
        };
        fixture.header.version =
            0x830778DB07086EB4u64 ^ 0x93EDAF889FD30B4A ^ 0xABD11AB62A6E886D ^ 0x9D4716CE3793900E;
        fixture.header.byteCount = size_of::<CompoundFixture>() as i32;
        fixture.header.materialCount = 1;
        fixture.header.materialOffset = offset_of!(CompoundFixture, material) as i32;
        fixture.header.capsuleCount = 1;
        fixture.header.capsuleOffset = offset_of!(CompoundFixture, capsule) as i32;
        fixture.header.hullCount = 1;
        fixture.header.hullOffset = offset_of!(CompoundFixture, hull) as i32;
        fixture.header.meshCount = 1;
        fixture.header.meshOffset = offset_of!(CompoundFixture, mesh) as i32;
        fixture.header.sphereCount = 1;
        fixture.header.sphereOffset = offset_of!(CompoundFixture, sphere) as i32;
        fixture.capsule.capsule.radius = 0.5;
        fixture.sphere.sphere.radius = 1.0;
        fixture
    }
    fn bytes(geometry: &QueryGeometry) -> Vec<u8> {
        geometry.canonical_bytes(LIMIT).unwrap()
    }

    #[test]
    fn canonical_primitives_are_le_finite_and_zero_normalized() {
        let mut sphere = primitive(ShapeType::Sphere);
        sphere.sphere.radius = 2.0;
        let original = bytes(&sphere);
        assert_eq!(&original[..21], b"box3d-query-geometry\0");
        assert_eq!(&original[21..24], &[1, 0, 0]);
        assert_eq!(&original[original.len() - 4..], &2.0f32.to_le_bytes());
        sphere.sphere.center.x = -0.0;
        assert_eq!(original, bytes(&sphere));
        sphere.sphere.radius = 3.0;
        assert_ne!(original, bytes(&sphere));
        sphere.sphere.radius = f32::INFINITY;
        assert!(sphere.canonical_bytes(LIMIT).is_err());
        sphere.sphere.radius = -1.0;
        assert!(sphere.canonical_bytes(LIMIT).is_err());
        let mut capsule = primitive(ShapeType::Capsule);
        let before = bytes(&capsule);
        capsule.capsule.center2.y = 1.0;
        assert_ne!(before, bytes(&capsule));
        capsule.capsule.center1.x = f32::NAN;
        assert!(capsule.canonical_bytes(LIMIT).is_err());
    }

    #[test]
    fn canonical_hull_retains_points_topology_and_planes_without_layout_cache() {
        let mut hull = unsafe { sys::b3MakeBoxHull(1.0, 2.0, 3.0) };
        let before = bytes(&copied(ShapeType::Hull, &hull));
        hull.base.hash ^= 42;
        hull.base.padding = 123;
        hull.base.surfaceArea = 999.0;
        assert_eq!(before, bytes(&copied(ShapeType::Hull, &hull)));
        hull.boxPoints[0].x += 0.5;
        assert_ne!(before, bytes(&copied(ShapeType::Hull, &hull)));
        hull.boxPoints[0].x -= 0.5;
        hull.boxEdges[0].next = (hull.boxEdges[0].next + 1) % 24;
        assert_ne!(before, bytes(&copied(ShapeType::Hull, &hull)));
        hull.boxEdges[0].origin = 255;
        assert!(
            copied(ShapeType::Hull, &hull)
                .canonical_bytes(LIMIT)
                .is_err()
        );
    }

    #[test]
    fn canonical_mesh_retains_scale_indices_material_and_flags() {
        let mut fixture = mesh_fixture();
        let original = bytes(&copied(ShapeType::Mesh, &fixture));
        fixture.header.hash = 99;
        fixture.header.treeHeight = 9;
        assert_eq!(original, bytes(&copied(ShapeType::Mesh, &fixture)));
        fixture.material = 1;
        assert_ne!(original, bytes(&copied(ShapeType::Mesh, &fixture)));
        fixture.material = 0;
        fixture.flags = 0x11;
        assert_ne!(original, bytes(&copied(ShapeType::Mesh, &fixture)));
        fixture.flags = 0;
        fixture.triangle.index2 = 2;
        assert_ne!(original, bytes(&copied(ShapeType::Mesh, &fixture)));
        fixture.triangle.index2 = 1;
        let mut scaled = copied(ShapeType::Mesh, &fixture);
        scaled.scale.x = -2.0;
        assert_ne!(original, bytes(&scaled));
        fixture.triangle.index1 = -1;
        assert!(
            copied(ShapeType::Mesh, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
    }

    #[test]
    fn canonical_height_field_retains_quantization_holes_flags_and_winding() {
        let mut fixture = height_fixture();
        let original = bytes(&copied(ShapeType::HeightField, &fixture));
        fixture.header.hash = 99;
        fixture.header.padding = [12; 3];
        assert_eq!(original, bytes(&copied(ShapeType::HeightField, &fixture)));
        fixture.material = 0xff;
        assert_ne!(original, bytes(&copied(ShapeType::HeightField, &fixture)));
        fixture.material = 0;
        fixture.flags[1] = 0x40;
        assert_ne!(original, bytes(&copied(ShapeType::HeightField, &fixture)));
        fixture.flags[1] = 0;
        fixture.header.clockwise = true;
        assert_ne!(original, bytes(&copied(ShapeType::HeightField, &fixture)));
        fixture.header.clockwise = false;
        fixture.heights[0] = 2;
        assert_ne!(original, bytes(&copied(ShapeType::HeightField, &fixture)));
        fixture.header.heightScale = f32::NAN;
        assert!(
            copied(ShapeType::HeightField, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
    }

    #[test]
    fn canonical_compound_uses_offset_instances_and_material_semantics() {
        let mut fixture = compound_fixture();
        let original = bytes(&copied(ShapeType::Compound, &fixture));
        // Distinct allocations and unrelated tree pointers are not identity.
        fixture.header.tree.nodes = std::ptr::dangling_mut();
        fixture.material.customColor = 0xff332211;
        assert_eq!(original, bytes(&copied(ShapeType::Compound, &fixture)));
        fixture.material.userMaterialId = 7;
        assert_ne!(original, bytes(&copied(ShapeType::Compound, &fixture)));
        fixture.material.userMaterialId = 0;
        fixture.hull.transform.p.x = 1.0;
        assert_ne!(original, bytes(&copied(ShapeType::Compound, &fixture)));
        fixture.hull.transform.p.x = 0.0;
        fixture.mesh.scale.y = 2.0;
        assert_ne!(original, bytes(&copied(ShapeType::Compound, &fixture)));
        fixture.mesh.scale.y = 1.0;
        fixture.sphere.sphere.radius = 3.0;
        assert_ne!(original, bytes(&copied(ShapeType::Compound, &fixture)));
        fixture.hull.hull_offset = u32::MAX;
        assert!(
            copied(ShapeType::Compound, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
    }

    #[test]
    fn canonical_geometry_bounds_counts_offsets_input_and_output() {
        let fixture = mesh_fixture();
        let geometry = copied(ShapeType::Mesh, &fixture);
        let expected = bytes(&geometry);
        assert!(geometry.canonical_bytes(geometry.byte_count() - 1).is_err());
        let mut encoder = GeometryEncoder {
            bytes: Vec::new(),
            limit: expected.len() - 25,
        };
        assert!(
            encoder
                .mesh(
                    GeometryView::root(geometry.bytes.as_deref().unwrap()),
                    point(1.0, 1.0, 1.0)
                )
                .is_err()
        );
        assert!(encoder.bytes.len() <= encoder.limit);
        let mut fixture = mesh_fixture();
        fixture.header.vertexCount = i32::MAX;
        assert!(
            copied(ShapeType::Mesh, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
        fixture.header.vertexCount = 3;
        fixture.header.vertexOffset = i32::MAX;
        assert!(
            copied(ShapeType::Mesh, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
        fixture.header.vertexOffset = offset_of!(MeshFixture, points) as i32 + 1;
        assert!(
            copied(ShapeType::Mesh, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
        fixture.header.vertexOffset = offset_of!(MeshFixture, points) as i32;
        fixture.header.byteCount = -1;
        assert!(
            copied(ShapeType::Mesh, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
        fixture.header.byteCount = size_of::<MeshFixture>() as i32;
        fixture.header.version = 0;
        assert!(
            copied(ShapeType::Mesh, &fixture)
                .canonical_bytes(LIMIT)
                .is_err()
        );
    }

    #[test]
    fn canonical_height_field_rejects_invalid_bool_before_typed_read() {
        let fixture = height_fixture();
        let mut geometry = copied(ShapeType::HeightField, &fixture);
        let storage = Arc::get_mut(geometry.bytes.as_mut().unwrap()).unwrap();
        let offset = offset_of!(sys::b3HeightFieldData, clockwise);
        // Corrupt only the owned byte allocation, never a live Rust bool object.
        unsafe {
            storage.ptr.as_ptr().add(offset).write(2);
        }
        assert!(geometry.canonical_bytes(LIMIT).is_err());
    }

    #[test]
    fn canonical_empty_arrays_require_zero_or_bounded_aligned_cursor() {
        let mut fixture = compound_fixture();
        fixture.header.capsuleCount = 0;
        fixture.header.capsuleOffset = 0;
        fixture.header.meshCount = 0;
        fixture.header.meshOffset = 0;
        fixture.header.hullCount = 0;
        fixture.header.hullOffset = 0;
        let baseline = bytes(&copied(ShapeType::Compound, &fixture));
        fixture.header.hullOffset = size_of::<CompoundFixture>() as i32;
        assert_eq!(baseline, bytes(&copied(ShapeType::Compound, &fixture)));
        fixture.header.hullOffset = offset_of!(CompoundFixture, hull) as i32;
        assert_eq!(baseline, bytes(&copied(ShapeType::Compound, &fixture)));
        for invalid in [
            -1,
            i32::MAX,
            1,
            offset_of!(CompoundFixture, hull) as i32 + 1,
        ] {
            fixture.header.hullOffset = invalid;
            assert!(
                copied(ShapeType::Compound, &fixture)
                    .canonical_bytes(LIMIT)
                    .is_err()
            );
        }
    }
}
