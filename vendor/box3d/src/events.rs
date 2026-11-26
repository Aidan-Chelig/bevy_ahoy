use std::{marker::PhantomData, mem::ManuallyDrop, slice};

use box3d_sys as sys;

use crate::{
    Result, handle,
    math::{Matrix3, SurfaceMaterial, Transform, Vec3},
    shape::{ShapeDef, raw_shape_def},
    world::World,
};

#[derive(Clone, Copy, Debug)]
pub struct WorldId {
    raw: sys::b3WorldId,
}

impl WorldId {
    pub(crate) fn from_raw(raw: sys::b3WorldId) -> Self {
        Self { raw }
    }

    pub const fn to_bits(self) -> u32 {
        ((self.raw.index1 as u32) << 16) | self.raw.generation as u32
    }

    pub const fn from_bits(bits: u32) -> Self {
        Self {
            raw: sys::b3WorldId {
                index1: (bits >> 16) as u16,
                generation: bits as u16,
            },
        }
    }

    pub fn is_valid(self) -> bool {
        handle::is_world_valid(self.raw)
    }
}

impl PartialEq for WorldId {
    fn eq(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Eq for WorldId {}

#[derive(Clone, Copy, Debug)]
pub struct BodyId {
    raw: sys::b3BodyId,
}

impl BodyId {
    pub(crate) fn from_raw(raw: sys::b3BodyId) -> Self {
        Self { raw }
    }

    pub const fn to_bits(self) -> u64 {
        ((self.raw.index1 as u64) << 32)
            | ((self.raw.world0 as u64) << 16)
            | self.raw.generation as u64
    }

    pub const fn from_bits(bits: u64) -> Self {
        Self {
            raw: sys::b3BodyId {
                index1: (bits >> 32) as i32,
                world0: (bits >> 16) as u16,
                generation: bits as u16,
            },
        }
    }

    pub fn is_valid(self) -> bool {
        handle::is_body_valid(self.raw)
    }

    /// Enumerate all attached joints, including disabled endpoints, with a hard
    /// allocation bound. This operation does not create owning joint handles.
    pub fn joint_ids_bounded(self, limit: usize) -> Result<Vec<JointId>> {
        if !self.is_valid() {
            return Err(crate::Error::InvalidBody);
        }
        // GetJoints returns the number WRITTEN, not total count for capacity0.
        // GetJointCount traverses no solver-set filter and includes disabled bodies.
        let count = unsafe { sys::b3Body_GetJointCount(self.raw) };
        let count = usize::try_from(count).map_err(|_| crate::Error::InvalidInput)?;
        if count > limit || count > i32::MAX as usize {
            return Err(crate::Error::InvalidInput);
        }
        let mut raw = Vec::new();
        raw.try_reserve_exact(count)
            .map_err(|_| crate::Error::Null)?;
        raw.resize(count, sys::b3JointId::default());
        let actual = unsafe { sys::b3Body_GetJoints(self.raw, raw.as_mut_ptr(), count as i32) };
        if actual < 0 || actual as usize != count {
            return Err(crate::Error::InvalidInput);
        }
        Ok(raw.into_iter().map(JointId::from_raw).collect())
    }

    /// Borrows this body from `world`, if the id is still valid and belongs to it.
    pub fn in_world(self, world: &World) -> Option<ManuallyDrop<crate::Body<'_>>> {
        (self.is_valid() && self.raw.world0 + 1 == world.raw().index1)
            .then(|| ManuallyDrop::new(crate::Body::from_raw(self.raw)))
    }

    pub fn destroy(self) {
        handle::destroy_body(self.raw);
    }

    pub fn transform(self) -> Option<Transform> {
        self.is_valid()
            .then(|| unsafe { sys::b3Body_GetTransform(self.raw) }.into())
    }

    pub fn set_transform(self, position: Vec3, rotation: crate::Quat) {
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetTransform(self.raw, position.into(), rotation.into()) };
    }

    pub fn set_target_transform(self, target: Transform, time_step: f32, wake: bool) {
        assert!(self.is_valid());
        assert!(time_step.is_finite() && time_step > 0.0);
        unsafe { sys::b3Body_SetTargetTransform(self.raw, target.into(), time_step, wake) };
    }

    pub fn body_type(self) -> crate::BodyType {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetType(self.raw) }.into()
    }

    pub fn set_body_type(self, body_type: crate::BodyType) {
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetType(self.raw, body_type.into()) };
    }

    pub fn linear_velocity(self) -> Vec3 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetLinearVelocity(self.raw) }.into()
    }

    pub fn set_linear_velocity(self, velocity: Vec3) {
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetLinearVelocity(self.raw, velocity.into()) };
    }

    pub fn angular_velocity(self) -> Vec3 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetAngularVelocity(self.raw) }.into()
    }

    pub fn set_angular_velocity(self, velocity: Vec3) {
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetAngularVelocity(self.raw, velocity.into()) };
    }

    pub fn world_point_velocity(self, world_point: Vec3) -> Vec3 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetWorldPointVelocity(self.raw, world_point.into()) }.into()
    }

    pub fn apply_linear_impulse(self, impulse: Vec3, point: Vec3, wake: bool) {
        assert!(self.is_valid());
        unsafe { sys::b3Body_ApplyLinearImpulse(self.raw, impulse.into(), point.into(), wake) };
    }

    pub fn inverse_mass(self) -> f32 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetInverseMass(self.raw) }
    }

    pub fn world_center_of_mass(self) -> Vec3 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetWorldCenterOfMass(self.raw) }.into()
    }

    pub fn world_inverse_rotational_inertia(self) -> Matrix3 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetWorldInverseRotationalInertia(self.raw) }.into()
    }

    pub fn set_linear_damping(self, damping: f32) {
        assert!(damping.is_finite() && damping >= 0.0);
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetLinearDamping(self.raw, damping) };
    }

    pub fn set_angular_damping(self, damping: f32) {
        assert!(damping.is_finite() && damping >= 0.0);
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetAngularDamping(self.raw, damping) };
    }

    pub fn set_sleep_threshold(self, threshold: f32) {
        assert!(threshold.is_finite() && threshold >= 0.0);
        assert!(self.is_valid());
        unsafe { sys::b3Body_SetSleepThreshold(self.raw, threshold) };
    }

    pub fn sleep_threshold(self) -> f32 {
        assert!(self.is_valid());
        unsafe { sys::b3Body_GetSleepThreshold(self.raw) }
    }

    pub fn create_box(self, half_extents: Vec3, def: ShapeDef) -> ShapeId {
        self.try_create_box(half_extents, def)
            .expect("box3d returned an invalid shape")
    }

    pub fn try_create_box(self, half_extents: Vec3, def: ShapeDef) -> Result<ShapeId> {
        assert!(self.is_valid());
        let raw_def = raw_shape_def(def);
        let hull = unsafe { sys::b3MakeBoxHull(half_extents.x, half_extents.y, half_extents.z) };
        handle::shape(unsafe { sys::b3CreateHullShape(self.raw, &raw_def, &hull.base) })
            .map(ShapeId::from_raw)
    }

    pub fn create_transformed_box(
        self,
        half_extents: Vec3,
        transform: Transform,
        def: ShapeDef,
    ) -> ShapeId {
        self.try_create_transformed_box(half_extents, transform, def)
            .expect("box3d returned an invalid shape")
    }

    pub fn try_create_transformed_box(
        self,
        half_extents: Vec3,
        transform: Transform,
        def: ShapeDef,
    ) -> Result<ShapeId> {
        assert!(self.is_valid());
        let raw_def = raw_shape_def(def);
        let hull = unsafe { sys::b3MakeBoxHull(half_extents.x, half_extents.y, half_extents.z) };
        handle::shape(unsafe {
            sys::b3CreateTransformedHullShape(
                self.raw,
                &raw_def,
                &hull.base,
                transform.into(),
                Vec3::new(1.0, 1.0, 1.0).into(),
            )
        })
        .map(ShapeId::from_raw)
    }

    pub fn create_sphere(self, center: Vec3, radius: f32, def: ShapeDef) -> ShapeId {
        self.try_create_sphere(center, radius, def)
            .expect("box3d returned an invalid shape")
    }

    pub fn try_create_sphere(self, center: Vec3, radius: f32, def: ShapeDef) -> Result<ShapeId> {
        assert!(self.is_valid());
        assert!(radius > 0.0);
        let raw_def = raw_shape_def(def);
        let sphere = sys::b3Sphere {
            center: center.into(),
            radius,
        };
        handle::shape(unsafe { sys::b3CreateSphereShape(self.raw, &raw_def, &sphere) })
            .map(ShapeId::from_raw)
    }
}

impl PartialEq for BodyId {
    fn eq(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Eq for BodyId {}

#[derive(Clone, Copy, Debug)]
pub struct ShapeId {
    raw: sys::b3ShapeId,
}

impl ShapeId {
    pub(crate) fn from_raw(raw: sys::b3ShapeId) -> Self {
        Self { raw }
    }

    pub const fn to_bits(self) -> u64 {
        ((self.raw.index1 as u64) << 32)
            | ((self.raw.world0 as u64) << 16)
            | self.raw.generation as u64
    }

    pub const fn from_bits(bits: u64) -> Self {
        Self {
            raw: sys::b3ShapeId {
                index1: (bits >> 32) as i32,
                world0: (bits >> 16) as u16,
                generation: bits as u16,
            },
        }
    }

    pub fn is_valid(self) -> bool {
        handle::is_shape_valid(self.raw)
    }

    /// Copy exact native geometry. This does not mutate the source shape or step its world.
    pub fn export_query_geometry(self, max_bytes: usize) -> crate::Result<crate::QueryGeometry> {
        if !self.is_valid() {
            return Err(crate::Error::InvalidInput);
        }
        crate::query_geometry::export(self.raw, max_bytes)
    }

    /// Copy trusted native geometry with a distinct byte-limit refusal.
    ///
    /// For sphere/capsule the metric is `size_of::<QueryGeometry>()`; for all
    /// other kinds it is the copied native-layout payload, including padding.
    /// The limit excludes Arc/header overhead, native allocations and canonical
    /// encoding scratch. Preliminary pointer/count/layout checks precede the
    /// limit, while compound conversion checks follow the copy. This is not a
    /// decoder for arbitrary bytes or comprehensive topology/offset validation.
    /// No source-world geometry is changed or stepped.
    pub fn export_query_geometry_limited(
        self,
        max_bytes: usize,
    ) -> std::result::Result<crate::QueryGeometry, crate::QueryGeometryExportError> {
        if !self.is_valid() {
            return Err(crate::QueryGeometryExportError::Geometry(
                crate::Error::InvalidInput,
            ));
        }
        crate::query_geometry::export_limited(self.raw, max_bytes)
    }

    pub fn destroy(self, update_body_mass: bool) {
        handle::destroy_shape(self.raw, update_body_mass);
    }

    pub fn set_surface_material(self, material: SurfaceMaterial) {
        assert!(self.is_valid());
        assert!(material.friction.is_finite() && material.friction >= 0.0);
        assert!(material.restitution.is_finite() && material.restitution >= 0.0);
        assert!(material.rolling_resistance.is_finite() && material.rolling_resistance >= 0.0);
        unsafe { sys::b3Shape_SetSurfaceMaterial(self.raw, material.into()) };
    }

    pub fn friction(self) -> f32 {
        assert!(self.is_valid());
        unsafe { sys::b3Shape_GetFriction(self.raw) }
    }

    pub fn enable_contact_events(self, enabled: bool) {
        assert!(self.is_valid());
        unsafe { sys::b3Shape_EnableContactEvents(self.raw, enabled) };
    }

    pub fn enable_sensor_events(self, enabled: bool) {
        assert!(self.is_valid());
        unsafe { sys::b3Shape_EnableSensorEvents(self.raw, enabled) };
    }
}

impl PartialEq for ShapeId {
    fn eq(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Eq for ShapeId {}

#[derive(Clone, Copy, Debug)]
pub struct ContactId {
    raw: sys::b3ContactId,
}

impl ContactId {
    pub(crate) fn from_raw(raw: sys::b3ContactId) -> Self {
        Self { raw }
    }

    pub(crate) fn raw(self) -> sys::b3ContactId {
        self.raw
    }

    pub const fn to_bits(self) -> [u32; 3] {
        [
            self.raw.index1 as u32,
            self.raw.world0 as u32,
            self.raw.generation,
        ]
    }

    pub const fn from_bits(bits: [u32; 3]) -> Self {
        Self {
            raw: sys::b3ContactId {
                index1: bits[0] as i32,
                world0: bits[1] as u16,
                padding: 0,
                generation: bits[2],
            },
        }
    }

    pub fn is_valid(self) -> bool {
        handle::is_contact_valid(self.raw)
    }
}

impl PartialEq for ContactId {
    fn eq(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Eq for ContactId {}

#[derive(Clone, Copy, Debug)]
pub struct JointId {
    raw: sys::b3JointId,
}

/// Immutable Distance configuration for positively classified control constraints.
/// Reading this does not classify the joint or attest collision readiness.
#[derive(Clone, Copy, Debug)]
pub struct DistanceJointSnapshot {
    pub world: WorldId,
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub local_frame_a: Transform,
    pub local_frame_b: Transform,
    pub collide_connected: bool,
    pub constraint_hertz: f32,
    pub constraint_damping_ratio: f32,
    pub force_threshold: f32,
    pub torque_threshold: f32,
    pub length: f32,
    pub enable_spring: bool,
    pub lower_spring_force: f32,
    pub upper_spring_force: f32,
    pub hertz: f32,
    pub damping_ratio: f32,
    pub enable_limit: bool,
    pub min_length: f32,
    pub max_length: f32,
    pub enable_motor: bool,
    pub max_motor_force: f32,
    pub motor_speed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceJointSnapshotError {
    InvalidHandle,
    WrongType,
    InvalidMembership,
}

impl std::fmt::Display for DistanceJointSnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidHandle => "invalid distance joint handle",
            Self::WrongType => "joint is not a distance joint",
            Self::InvalidMembership => "distance joint endpoints do not belong to its world",
        })
    }
}

impl std::error::Error for DistanceJointSnapshotError {}
impl JointId {
    pub(crate) fn from_raw(raw: sys::b3JointId) -> Self {
        Self { raw }
    }

    pub const fn to_bits(self) -> u64 {
        ((self.raw.index1 as u64) << 32)
            | ((self.raw.world0 as u64) << 16)
            | self.raw.generation as u64
    }

    pub const fn from_bits(bits: u64) -> Self {
        Self {
            raw: sys::b3JointId {
                index1: (bits >> 32) as i32,
                world0: (bits >> 16) as u16,
                generation: bits as u16,
            },
        }
    }

    pub fn is_valid(self) -> bool {
        handle::is_joint_valid(self.raw)
    }
    /// Read every authored Distance setting without creating an owning handle.
    /// Current length, forces, impulses and other solved state are excluded.
    pub fn distance_snapshot(
        self,
    ) -> std::result::Result<DistanceJointSnapshot, DistanceJointSnapshotError> {
        use DistanceJointSnapshotError::{InvalidHandle, InvalidMembership, WrongType};
        if !self.is_valid() {
            return Err(InvalidHandle);
        }
        unsafe {
            let kind: crate::JointType = sys::b3Joint_GetType(self.raw).into();
            if kind != crate::JointType::Distance {
                return Err(WrongType);
            }
            let world = WorldId::from_raw(sys::b3Joint_GetWorld(self.raw));
            let body_a = BodyId::from_raw(sys::b3Joint_GetBodyA(self.raw));
            let body_b = BodyId::from_raw(sys::b3Joint_GetBodyB(self.raw));
            if !world.is_valid() || !body_a.is_valid() || !body_b.is_valid() || body_a == body_b {
                return Err(InvalidMembership);
            }
            if WorldId::from_raw(sys::b3Body_GetWorld(body_a.raw)) != world
                || WorldId::from_raw(sys::b3Body_GetWorld(body_b.raw)) != world
            {
                return Err(InvalidMembership);
            }
            let mut constraint_hertz = 0.0;
            let mut constraint_damping_ratio = 0.0;
            sys::b3Joint_GetConstraintTuning(
                self.raw,
                &mut constraint_hertz,
                &mut constraint_damping_ratio,
            );
            let mut lower_spring_force = 0.0;
            let mut upper_spring_force = 0.0;
            sys::b3DistanceJoint_GetSpringForceRange(
                self.raw,
                &mut lower_spring_force,
                &mut upper_spring_force,
            );
            Ok(DistanceJointSnapshot {
                world,
                body_a,
                body_b,
                local_frame_a: sys::b3Joint_GetLocalFrameA(self.raw).into(),
                local_frame_b: sys::b3Joint_GetLocalFrameB(self.raw).into(),
                collide_connected: sys::b3Joint_GetCollideConnected(self.raw),
                constraint_hertz,
                constraint_damping_ratio,
                force_threshold: sys::b3Joint_GetForceThreshold(self.raw),
                torque_threshold: sys::b3Joint_GetTorqueThreshold(self.raw),
                length: sys::b3DistanceJoint_GetLength(self.raw),
                enable_spring: sys::b3DistanceJoint_IsSpringEnabled(self.raw),
                lower_spring_force,
                upper_spring_force,
                hertz: sys::b3DistanceJoint_GetSpringHertz(self.raw),
                damping_ratio: sys::b3DistanceJoint_GetSpringDampingRatio(self.raw),
                enable_limit: sys::b3DistanceJoint_IsLimitEnabled(self.raw),
                min_length: sys::b3DistanceJoint_GetMinLength(self.raw),
                max_length: sys::b3DistanceJoint_GetMaxLength(self.raw),
                enable_motor: sys::b3DistanceJoint_IsMotorEnabled(self.raw),
                max_motor_force: sys::b3DistanceJoint_GetMaxMotorForce(self.raw),
                motor_speed: sys::b3DistanceJoint_GetMotorSpeed(self.raw),
            })
        }
    }
}

impl PartialEq for JointId {
    fn eq(&self, other: &Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Eq for JointId {}

pub struct BodyEvents<'world> {
    raw: sys::b3BodyEvents,
    _world: PhantomData<&'world World>,
}

#[derive(Clone, Copy, Debug)]
pub struct BodyMoveEvent {
    pub body: BodyId,
    pub user_data: usize,
    pub transform: Transform,
    pub fell_asleep: bool,
}

impl BodyEvents<'_> {
    pub fn moves(&self) -> impl Iterator<Item = BodyMoveEvent> + '_ {
        events(self.raw.moveEvents, self.raw.moveCount)
            .iter()
            .map(|event| BodyMoveEvent {
                body: BodyId::from_raw(event.bodyId),
                user_data: event.userData as usize,
                transform: event.transform.into(),
                fell_asleep: event.fellAsleep,
            })
    }
}

pub struct SensorEvents<'world> {
    raw: sys::b3SensorEvents,
    _world: PhantomData<&'world World>,
}

#[derive(Clone, Copy, Debug)]
pub struct SensorTouchEvent {
    pub sensor: ShapeId,
    pub visitor: ShapeId,
}

impl SensorEvents<'_> {
    pub fn begins(&self) -> impl Iterator<Item = SensorTouchEvent> + '_ {
        events(self.raw.beginEvents, self.raw.beginCount)
            .iter()
            .map(sensor_event)
    }

    pub fn ends(&self) -> impl Iterator<Item = SensorTouchEvent> + '_ {
        events(self.raw.endEvents, self.raw.endCount)
            .iter()
            .map(sensor_event)
    }
}

pub struct ContactEvents<'world> {
    raw: sys::b3ContactEvents,
    _world: PhantomData<&'world World>,
}

#[derive(Clone, Copy, Debug)]
pub struct ContactTouchEvent {
    pub shape_a: ShapeId,
    pub shape_b: ShapeId,
    pub contact: ContactId,
}

#[derive(Clone, Copy, Debug)]
pub struct ContactHitEvent {
    pub shape_a: ShapeId,
    pub shape_b: ShapeId,
    pub contact: ContactId,
    pub point: Vec3,
    pub normal: Vec3,
    pub approach_speed: f32,
    pub user_material_id_a: u64,
    pub user_material_id_b: u64,
}

impl ContactEvents<'_> {
    pub fn begins(&self) -> impl Iterator<Item = ContactTouchEvent> + '_ {
        events(self.raw.beginEvents, self.raw.beginCount)
            .iter()
            .map(contact_begin_event)
    }

    pub fn ends(&self) -> impl Iterator<Item = ContactTouchEvent> + '_ {
        events(self.raw.endEvents, self.raw.endCount)
            .iter()
            .map(contact_end_event)
    }

    pub fn hits(&self) -> impl Iterator<Item = ContactHitEvent> + '_ {
        events(self.raw.hitEvents, self.raw.hitCount)
            .iter()
            .map(|event| ContactHitEvent {
                shape_a: ShapeId::from_raw(event.shapeIdA),
                shape_b: ShapeId::from_raw(event.shapeIdB),
                contact: ContactId::from_raw(event.contactId),
                point: event.point.into(),
                normal: event.normal.into(),
                approach_speed: event.approachSpeed,
                user_material_id_a: event.userMaterialIdA,
                user_material_id_b: event.userMaterialIdB,
            })
    }
}

pub struct JointEvents<'world> {
    raw: sys::b3JointEvents,
    _world: PhantomData<&'world World>,
}

#[derive(Clone, Copy, Debug)]
pub struct JointEvent {
    pub joint: JointId,
    pub user_data: usize,
}

impl JointEvents<'_> {
    pub fn iter(&self) -> impl Iterator<Item = JointEvent> + '_ {
        events(self.raw.jointEvents, self.raw.count)
            .iter()
            .map(|event| JointEvent {
                joint: JointId::from_raw(event.jointId),
                user_data: event.userData as usize,
            })
    }
}

impl World {
    pub fn id(&self) -> WorldId {
        WorldId::from_raw(self.raw())
    }

    pub fn body_events(&self) -> BodyEvents<'_> {
        BodyEvents {
            raw: unsafe { sys::b3World_GetBodyEvents(self.raw()) },
            _world: PhantomData,
        }
    }

    pub fn sensor_events(&self) -> SensorEvents<'_> {
        SensorEvents {
            raw: unsafe { sys::b3World_GetSensorEvents(self.raw()) },
            _world: PhantomData,
        }
    }

    pub fn contact_events(&self) -> ContactEvents<'_> {
        ContactEvents {
            raw: unsafe { sys::b3World_GetContactEvents(self.raw()) },
            _world: PhantomData,
        }
    }

    pub fn joint_events(&self) -> JointEvents<'_> {
        JointEvents {
            raw: unsafe { sys::b3World_GetJointEvents(self.raw()) },
            _world: PhantomData,
        }
    }
}

fn events<'a, T>(events: *const T, count: i32) -> &'a [T] {
    if count <= 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(events, count as usize) }
    }
}

fn sensor_event<T: SensorTouch>(event: &T) -> SensorTouchEvent {
    SensorTouchEvent {
        sensor: ShapeId::from_raw(event.sensor()),
        visitor: ShapeId::from_raw(event.visitor()),
    }
}

trait SensorTouch {
    fn sensor(&self) -> sys::b3ShapeId;
    fn visitor(&self) -> sys::b3ShapeId;
}

impl SensorTouch for sys::b3SensorBeginTouchEvent {
    fn sensor(&self) -> sys::b3ShapeId {
        self.sensorShapeId
    }

    fn visitor(&self) -> sys::b3ShapeId {
        self.visitorShapeId
    }
}

impl SensorTouch for sys::b3SensorEndTouchEvent {
    fn sensor(&self) -> sys::b3ShapeId {
        self.sensorShapeId
    }

    fn visitor(&self) -> sys::b3ShapeId {
        self.visitorShapeId
    }
}

fn contact_begin_event(event: &sys::b3ContactBeginTouchEvent) -> ContactTouchEvent {
    ContactTouchEvent {
        shape_a: ShapeId::from_raw(event.shapeIdA),
        shape_b: ShapeId::from_raw(event.shapeIdB),
        contact: ContactId::from_raw(event.contactId),
    }
}

fn contact_end_event(event: &sys::b3ContactEndTouchEvent) -> ContactTouchEvent {
    ContactTouchEvent {
        shape_a: ShapeId::from_raw(event.shapeIdA),
        shape_b: ShapeId::from_raw(event.shapeIdB),
        contact: ContactId::from_raw(event.contactId),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BodyDef, DistanceJointDef, RevoluteJointDef, ShapeDef};

    #[test]
    fn bounded_joint_adjacency_includes_disabled_endpoints_without_owning_handles() {
        let world = World::new(Vec3::ZERO);
        let a = world.create_body(BodyDef::kinematic_at(Vec3::ZERO));
        let b = world.create_body(BodyDef::dynamic_at(Vec3::new(1.0, 0.0, 0.0)));
        let joint = world.create_distance_joint(DistanceJointDef::new(&a, &b));
        let id = joint.id();
        assert!(a.id().joint_ids_bounded(0).is_err());
        assert_eq!(a.id().joint_ids_bounded(1).unwrap(), vec![id]);
        b.set_enabled(false);
        assert_eq!(a.id().joint_ids_bounded(1).unwrap(), vec![id]);
        assert_eq!(b.id().joint_ids_bounded(1).unwrap(), vec![id]);
        assert!(joint.is_valid());
        drop(joint);
        assert!(a.id().joint_ids_bounded(0).unwrap().is_empty());
        let stale = a.id();
        drop(a);
        assert!(stale.joint_ids_bounded(1).is_err());
    }

    #[test]
    fn ids_round_trip_through_stable_bits() {
        let world_bits = 0x0012_0034;
        let body_bits = 0x0000_0042_0007_0011;
        let shape_bits = 0x0000_0043_0007_0012;
        let joint_bits = 0x0000_0044_0007_0013;
        let contact_bits = [42, 7, 99];

        let world = WorldId::from_bits(world_bits);
        assert_eq!(world.to_bits(), world_bits);
        assert_eq!(WorldId::from_bits(world.to_bits()), world);

        let body = BodyId::from_bits(body_bits);
        assert_eq!(body.to_bits(), body_bits);
        assert_eq!(BodyId::from_bits(body.to_bits()), body);

        let shape = ShapeId::from_bits(shape_bits);
        assert_eq!(shape.to_bits(), shape_bits);
        assert_eq!(ShapeId::from_bits(shape.to_bits()), shape);

        let joint = JointId::from_bits(joint_bits);
        assert_eq!(joint.to_bits(), joint_bits);
        assert_eq!(JointId::from_bits(joint.to_bits()), joint);

        let contact = ContactId::from_bits(contact_bits);
        assert_eq!(contact.to_bits(), contact_bits);
        assert_eq!(ContactId::from_bits(contact.to_bits()), contact);
    }

    #[test]
    fn world_id_reports_valid_world() {
        let world = World::default();
        let id = world.id();
        assert!(id.is_valid());
        assert_eq!(WorldId::from_bits(id.to_bits()), id);
    }

    #[test]
    fn body_events_report_moving_dynamic_body() {
        let world = World::new(Vec3::ZERO);
        let body = world.create_body(BodyDef::dynamic_at(Vec3::ZERO));
        let _shape = body.create_box(
            Vec3::new(0.5, 0.5, 0.5),
            ShapeDef {
                density: 1.0,
                friction: 0.3,
                ..ShapeDef::default()
            },
        );

        body.set_user_data(0x1234);
        body.set_linear_velocity(Vec3::new(1.0, 0.0, 0.0));
        world.step(1.0 / 60.0, 4);

        let moved = world.body_events().moves().any(|event| {
            event.body.is_valid()
                && event.user_data == 0x1234
                && event.transform.p.x > 0.0
                && !event.fell_asleep
        });
        assert!(moved);
    }

    #[test]
    fn body_id_methods_can_own_detached_body() {
        let world = World::new(Vec3::ZERO);
        let id = world.spawn_body(BodyDef::dynamic_at(Vec3::ZERO));
        let shape = id.create_sphere(
            Vec3::ZERO,
            0.5,
            ShapeDef {
                density: 1.0,
                ..ShapeDef::default()
            },
        );
        let box_shape = id.create_transformed_box(
            Vec3::new(0.25, 0.25, 0.25),
            Transform::new(Vec3::new(0.25, 0.0, 0.0), crate::math::Quat::IDENTITY),
            ShapeDef {
                density: 1.0,
                ..ShapeDef::default()
            },
        );

        id.set_linear_velocity(Vec3::new(1.0, 0.0, 0.0));
        world.step(1.0 / 60.0, 4);

        assert!(shape.is_valid());
        assert!(box_shape.is_valid());
        assert!(id.transform().unwrap().p.x > 0.0);

        id.destroy();
        assert!(!id.is_valid());
    }

    #[test]
    fn contact_events_report_begin_touch() {
        let world = World::default();
        let ground = world.create_body(BodyDef::static_at(Vec3::new(0.0, -0.5, 0.0)));
        let _ground_shape = ground.create_box(Vec3::new(10.0, 0.5, 10.0), ShapeDef::default());
        let body = world.create_body(BodyDef::dynamic_at(Vec3::new(0.0, 4.0, 0.0)));
        let _shape = body.create_sphere(
            Vec3::ZERO,
            0.5,
            ShapeDef {
                density: 1.0,
                friction: 0.3,
                enable_contact_events: true,
                ..ShapeDef::default()
            },
        );

        let mut saw_begin = false;
        for _ in 0..120 {
            world.step(1.0 / 60.0, 4);
            saw_begin |= world
                .contact_events()
                .begins()
                .any(|event| event.shape_a.is_valid() && event.shape_b.is_valid());
        }

        assert!(saw_begin);
    }

    #[test]
    fn sensor_events_report_begin_overlap() {
        let world = World::new(Vec3::ZERO);
        let sensor_body = world.create_body(BodyDef::static_at(Vec3::ZERO));
        let _sensor = sensor_body.create_box(
            Vec3::new(1.0, 1.0, 1.0),
            ShapeDef {
                is_sensor: true,
                enable_sensor_events: true,
                ..ShapeDef::default()
            },
        );
        let visitor_body = world.create_body(BodyDef::dynamic_at(Vec3::ZERO));
        let _visitor = visitor_body.create_sphere(
            Vec3::ZERO,
            0.25,
            ShapeDef {
                density: 1.0,
                friction: 0.3,
                enable_sensor_events: true,
                ..ShapeDef::default()
            },
        );

        world.step(1.0 / 60.0, 4);

        assert!(
            world
                .sensor_events()
                .begins()
                .any(|event| event.sensor.is_valid() && event.visitor.is_valid())
        );
    }
    #[test]
    fn distance_snapshot_reads_all_authored_and_disabled_configuration() {
        let world = World::new(Vec3::ZERO);
        let a = world.create_body(BodyDef::kinematic_at(Vec3::ZERO));
        let b = world.create_body(BodyDef::dynamic_at(Vec3::new(1.0, 0.0, 0.0)));
        let mut def = DistanceJointDef::new(&a, &b);
        def.base.local_frame_a.p = Vec3::new(0.25, 0.5, 0.75);
        def.base.local_frame_b.p = Vec3::new(-0.25, -0.5, -0.75);
        def.base.collide_connected = true;
        def.base.constraint_hertz = 17.0;
        def.base.constraint_damping_ratio = 0.75;
        def.base.force_threshold = 123.0;
        def.base.torque_threshold = 456.0;
        def.length = 1.25;
        def.enable_spring = false;
        def.lower_spring_force = -12.0;
        def.upper_spring_force = 34.0;
        def.hertz = 3.0;
        def.damping_ratio = 0.9;
        def.enable_limit = false;
        def.min_length = 0.5;
        def.max_length = 2.5;
        def.enable_motor = false;
        def.max_motor_force = 42.0;
        def.motor_speed = -2.0;
        let joint = world.create_distance_joint(def);
        let snapshot = joint.id().distance_snapshot().unwrap();
        assert_eq!(
            snapshot.world,
            WorldId::from_raw(unsafe { sys::b3Body_GetWorld(a.id().raw) })
        );
        assert_eq!((snapshot.body_a, snapshot.body_b), (a.id(), b.id()));
        for (actual, expected) in [
            (snapshot.local_frame_a.p.x, def.base.local_frame_a.p.x),
            (snapshot.local_frame_a.p.y, def.base.local_frame_a.p.y),
            (snapshot.local_frame_a.p.z, def.base.local_frame_a.p.z),
            (snapshot.local_frame_b.p.x, def.base.local_frame_b.p.x),
            (snapshot.local_frame_b.p.y, def.base.local_frame_b.p.y),
            (snapshot.local_frame_b.p.z, def.base.local_frame_b.p.z),
            (snapshot.local_frame_a.q.s, def.base.local_frame_a.q.s),
            (snapshot.local_frame_b.q.s, def.base.local_frame_b.q.s),
            (snapshot.constraint_hertz, def.base.constraint_hertz),
            (
                snapshot.constraint_damping_ratio,
                def.base.constraint_damping_ratio,
            ),
            (snapshot.force_threshold, def.base.force_threshold),
            (snapshot.torque_threshold, def.base.torque_threshold),
            (snapshot.length, def.length),
            (snapshot.lower_spring_force, def.lower_spring_force),
            (snapshot.upper_spring_force, def.upper_spring_force),
            (snapshot.hertz, def.hertz),
            (snapshot.damping_ratio, def.damping_ratio),
            (snapshot.min_length, def.min_length),
            (snapshot.max_length, def.max_length),
            (snapshot.max_motor_force, def.max_motor_force),
            (snapshot.motor_speed, def.motor_speed),
        ] {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        assert!(snapshot.collide_connected);
        assert!(!snapshot.enable_spring && !snapshot.enable_limit && !snapshot.enable_motor);
        assert!(joint.is_valid());
    }

    #[test]
    fn distance_snapshot_reads_native_defaults_and_clamped_zero_length() {
        let world = World::new(Vec3::ZERO);
        let a = world.create_body(BodyDef::kinematic_at(Vec3::ZERO));
        let b = world.create_body(BodyDef::dynamic_at(Vec3::new(1.0, 0.0, 0.0)));
        let mut def = DistanceJointDef::new(&a, &b);
        def.length = 0.0;
        let joint = world.create_distance_joint(def);
        let snapshot = joint.id().distance_snapshot().unwrap();
        // Creation normalizes zero lengths. Observe the actual settings, not the plan.
        assert!(snapshot.length > 0.0);
        assert_eq!(snapshot.length, joint.length());
        assert_eq!(
            (snapshot.min_length, snapshot.max_length),
            (joint.min_length(), joint.max_length())
        );
        assert_eq!(snapshot.enable_spring, def.enable_spring);
        assert_eq!(snapshot.enable_limit, def.enable_limit);
        assert_eq!(snapshot.enable_motor, def.enable_motor);
        assert_eq!(
            (snapshot.lower_spring_force, snapshot.upper_spring_force),
            (def.lower_spring_force, def.upper_spring_force)
        );
        assert_eq!(
            (snapshot.hertz, snapshot.damping_ratio),
            (def.hertz, def.damping_ratio)
        );
        assert_eq!(
            (snapshot.max_motor_force, snapshot.motor_speed),
            (def.max_motor_force, def.motor_speed)
        );
        assert_eq!(
            (snapshot.constraint_hertz, snapshot.constraint_damping_ratio),
            (def.base.constraint_hertz, def.base.constraint_damping_ratio)
        );
        assert_eq!(
            (snapshot.force_threshold, snapshot.torque_threshold),
            (def.base.force_threshold, def.base.torque_threshold)
        );
    }

    #[test]
    fn distance_snapshot_rereads_live_settings_without_owning_or_destroying_joint() {
        let world = World::new(Vec3::ZERO);
        let a = world.create_body(BodyDef::kinematic_at(Vec3::ZERO));
        let b = world.create_body(BodyDef::dynamic_at(Vec3::new(1.0, 0.0, 0.0)));
        let joint = world.create_distance_joint(DistanceJointDef::new(&a, &b));
        let id = joint.id();
        joint.set_length(1.5);
        joint.set_spring_enabled(true);
        joint.set_spring_force_range(-20.0, 30.0);
        joint.set_spring_hertz(4.0);
        joint.set_spring_damping_ratio(0.7);
        joint.set_limit_enabled(true);
        joint.set_length_range(0.5, 2.0);
        joint.set_motor_enabled(true);
        joint.set_max_motor_force(50.0);
        joint.set_motor_speed(-3.0);
        b.set_enabled(false);
        for _ in 0..3 {
            let snapshot = id.distance_snapshot().unwrap();
            assert_eq!(snapshot.body_b, b.id());
            assert_eq!(snapshot.length, 1.5);
            assert!(snapshot.enable_spring && snapshot.enable_limit && snapshot.enable_motor);
            assert_eq!(
                (snapshot.lower_spring_force, snapshot.upper_spring_force),
                (-20.0, 30.0)
            );
            assert_eq!((snapshot.hertz, snapshot.damping_ratio), (4.0, 0.7));
            assert_eq!((snapshot.min_length, snapshot.max_length), (0.5, 2.0));
            assert_eq!(
                (snapshot.max_motor_force, snapshot.motor_speed),
                (50.0, -3.0)
            );
            assert!(joint.is_valid());
        }
        drop(joint);
        assert_eq!(
            id.distance_snapshot().unwrap_err(),
            DistanceJointSnapshotError::InvalidHandle
        );
        assert!(a.id().joint_ids_bounded(0).unwrap().is_empty());
    }

    #[test]
    fn distance_snapshot_rejects_stale_wrong_type_and_foreign_world_handles() {
        let world = World::new(Vec3::ZERO);
        let other_world = World::new(Vec3::ZERO);
        let a = world.create_body(BodyDef::dynamic_at(Vec3::ZERO));
        let b = world.create_body(BodyDef::dynamic_at(Vec3::new(1.0, 0.0, 0.0)));
        let joint = world.create_revolute_joint(RevoluteJointDef::new(&a, &b));
        assert_eq!(
            joint.id().distance_snapshot().unwrap_err(),
            DistanceJointSnapshotError::WrongType
        );
        assert!(joint.is_valid());
        let distance = world.create_distance_joint(DistanceJointDef::new(&a, &b));
        let snapshot = distance.id().distance_snapshot().unwrap();
        let other = other_world.create_body(BodyDef::dynamic_at(Vec3::ZERO));
        let other_id = WorldId::from_raw(unsafe { sys::b3Body_GetWorld(other.id().raw) });
        assert_ne!(snapshot.world, other_id);
        assert_eq!((snapshot.body_a, snapshot.body_b), (a.id(), b.id()));
        let mut foreign_raw = distance.id().raw;
        foreign_raw.world0 = other.id().raw.world0;
        let foreign = JointId::from_raw(foreign_raw);
        assert_eq!(
            foreign.distance_snapshot().unwrap_err(),
            DistanceJointSnapshotError::InvalidHandle
        );
        assert_eq!(
            JointId::from_bits(0).distance_snapshot().unwrap_err(),
            DistanceJointSnapshotError::InvalidHandle
        );
        assert!(distance.is_valid());
    }
}
