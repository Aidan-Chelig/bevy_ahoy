//! Box3D interop and a lightweight Bevy 0.18 runtime.
//!
//! This module is enabled with the `box3d` feature and re-exports the
//! low-level [`box3d`] crate and the Bevy adapter [`bevy_box3d`].
//!
//! At the time this feature was added, `bevy_box3d` targets Bevy 0.19 while
//! Ahoy targets Bevy 0.18. [`AhoyBox3dPlugin`] provides a native Box3D runtime
//! and Source-style character controller that compile on Ahoy's Bevy version;
//! [`bevy_box3d`] is re-exported for projects that can use its Bevy 0.19
//! integration directly.

use bevy_app::{FixedUpdate, Plugin, PostUpdate};
use bevy_ecs::{
    intern::Interned,
    prelude::*,
    schedule::ScheduleLabel,
    system::{NonSend, NonSendMut},
};
#[cfg(test)]
use bevy_math::Vec2;
use bevy_math::{Dir3, Mat3, Quat, Vec3, Vec3Swizzles};
use bevy_reflect::Reflect;
use bevy_time::{Stopwatch, Time};
use bevy_transform::{
    helper::TransformHelper,
    prelude::{GlobalTransform, Transform},
};
use core::time::Duration;
use std::collections::{HashMap, HashSet};

use crate::{
    CharacterController, CharacterControllerOutput, CharacterLook, MantleOutput, TouchingEntity,
    input::AccumulatedInput,
    kcc,
    water::{WaterLevel, WaterState},
};

pub use ::bevy_box3d;
pub use ::box3d;

mod pickup_obligations;
pub use pickup_obligations::{
    PickupObligation, PickupObligations, RawPickupError, box3d_pickup_obligations,
};

const MAX_BOX3D_DEPENETRATION_PLANES: usize = 8;
const MAX_BOX3D_CLIP_PASSES: usize = 32;

/// Common Box3D imports for users experimenting with the `box3d` feature.
pub mod prelude {
    pub use super::{
        AhoyBox3dBody, AhoyBox3dCollider, AhoyBox3dConfig, AhoyBox3dPlugin, AhoyBox3dShape,
        AhoyBox3dSystems, AhoyBox3dVelocity, Box3dBodyType, Box3dCastHit, Box3dCharacterController,
        Box3dCharacterControllerOrder, Box3dCharacterControllerState, Box3dColliderShape,
        Box3dHoldPassage, Box3dHolding, Box3dLadder, Box3dMantleState, Box3dPickupAction,
        Box3dPickupActor, Box3dPickupDebugState, Box3dPickupInput,
        Box3dPickupInputExternallyDriven, Box3dRuntime, Box3dWater,
        bevy_box3d::{
            Box3dBody, Box3dConfig, Box3dContactEnded, Box3dContactHit, Box3dContactStarted,
            Box3dDebugConfig, Box3dDebugPlugin, Box3dPlugin, Box3dSensorEnded, Box3dSensorStarted,
            Box3dSet, Box3dShape, Box3dStats, Box3dWorld, Collider, ColliderParent, Damping,
            RigidBody, SleepThreshold, Velocity,
        },
        box3d::{
            BodyDef, BodyId, BodyType, CollisionPlane, Filter, MoverCapsule, QueryFilter, ShapeDef,
            ShapeId, ShapeProxy, SurfaceMaterial, World, clip_vector, solve_planes,
        },
        box3d_character_points, calculate_box3d_linear_push_impulse, calculate_box3d_push_impulse,
        calculate_box3d_push_velocity,
    };
}

/// Bevy 0.18-compatible Box3D runtime plugin.
#[derive(Clone, Copy, Debug)]
pub struct AhoyBox3dPlugin {
    pub config: AhoyBox3dConfig,
    pub schedule: Interned<dyn ScheduleLabel>,
}

impl Default for AhoyBox3dPlugin {
    fn default() -> Self {
        Self {
            config: AhoyBox3dConfig::default(),
            schedule: FixedUpdate.intern(),
        }
    }
}

impl AhoyBox3dPlugin {
    /// Create a Box3D runtime plugin that ticks in the given schedule.
    pub fn new(schedule: impl ScheduleLabel) -> Self {
        Self {
            schedule: schedule.intern(),
            ..Default::default()
        }
    }

    /// Create a Box3D runtime plugin with custom config in [`FixedUpdate`].
    pub fn with_config(config: AhoyBox3dConfig) -> Self {
        Self {
            config,
            ..Default::default()
        }
    }
}

impl Plugin for AhoyBox3dPlugin {
    fn build(&self, app: &mut bevy_app::App) {
        app.register_type::<Box3dCharacterController>()
            .register_type::<Box3dCharacterControllerState>()
            .register_type::<Box3dCastHit>()
            .register_type::<Box3dMantleState>()
            .register_type::<Box3dArticulatedPickupConfig>()
            .add_message::<Box3dPickupInput>()
            .init_resource::<Box3dPickupDebugState>()
            .init_resource::<Box3dPickupConstraints>()
            .init_resource::<Box3dArticulatedPickupConfig>()
            .insert_resource(self.config)
            .insert_non_send(Box3dRuntime::new(self.config))
            .configure_sets(
                self.schedule,
                (
                    AhoyBox3dSystems::PrepareNative,
                    AhoyBox3dSystems::NativeSynchronized,
                    AhoyBox3dSystems::Step,
                )
                    .chain()
                    .in_set(AhoyBox3dSystems::Tick),
            )
            .configure_sets(
                self.schedule,
                (
                    AhoyBox3dStepSystems::ControlMutation,
                    AhoyBox3dStepSystems::FlushControl,
                    AhoyBox3dStepSystems::PrePhysicsValidation,
                    AhoyBox3dStepSystems::Physics,
                )
                    .chain()
                    .in_set(AhoyBox3dSystems::Step),
            )
            .add_systems(
                self.schedule,
                (
                    cleanup_box3d_shapes,
                    cleanup_box3d_bodies,
                    create_box3d_bodies,
                    create_box3d_shapes,
                    sync_box3d_body_changes,
                    sync_box3d_velocity_changes,
                    bevy_ecs::schedule::ApplyDeferred,
                )
                    .chain()
                    .in_set(AhoyBox3dSystems::PrepareNative),
            )
            .add_systems(
                self.schedule,
                (
                    handle_box3d_pickup_input,
                    bevy_ecs::schedule::ApplyDeferred,
                    update_box3d_pickup_holds,
                )
                    .chain()
                    .in_set(AhoyBox3dStepSystems::ControlMutation),
            )
            .add_systems(
                self.schedule,
                bevy_ecs::schedule::ApplyDeferred.in_set(AhoyBox3dStepSystems::FlushControl),
            )
            .add_systems(
                self.schedule,
                (
                    step_box3d,
                    run_box3d_kcc,
                    spin_box3d_character_look,
                    apply_box3d_kcc_impulses,
                )
                    .chain()
                    .in_set(AhoyBox3dStepSystems::Physics),
            )
            .add_systems(
                PostUpdate,
                writeback_box3d_transforms.in_set(AhoyBox3dSystems::Writeback),
            );
    }
}

/// Register native reconciliation only, without pickup, time advancement or KCC.
/// The caller orders `PrepareNative` after external materializer command flushes.
pub fn add_box3d_native_preparation_systems(app: &mut bevy_app::App, schedule: impl ScheduleLabel) {
    app.add_systems(
        schedule,
        (
            cleanup_box3d_shapes,
            cleanup_box3d_bodies,
            create_box3d_bodies,
            create_box3d_shapes,
            sync_box3d_body_changes,
            sync_box3d_velocity_changes,
            bevy_ecs::schedule::ApplyDeferred,
        )
            .chain()
            .in_set(AhoyBox3dSystems::PrepareNative),
    );
}

/// Register the existing KCC against an isolated collision-proxy scene.
///
/// Insert [`AhoyBox3dConfig`], [`Box3dRuntime`] as a non-send resource, and
/// [`Time`] before running this schedule. Only characters in this world are
/// predicted. Proxy transforms/velocities are synchronized, but the native world
/// is never stepped and no pickup constraints or dynamic-body impulses run.
/// Do not also install [`AhoyBox3dPlugin`] on this same schedule/world.
pub fn add_box3d_prediction_systems(app: &mut bevy_app::App, schedule: impl ScheduleLabel) {
    app.add_systems(
        schedule,
        (
            cleanup_box3d_shapes,
            cleanup_box3d_bodies,
            create_box3d_bodies,
            create_box3d_shapes,
            sync_box3d_body_changes,
            sync_box3d_velocity_changes,
            run_box3d_kcc,
            spin_box3d_character_look,
        )
            .chain(),
    );
}

#[derive(SystemSet, Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum AhoyBox3dSystems {
    Tick,
    /// Native creation, cleanup, and body/velocity changes.
    /// Ends with an explicit deferred-command flush before the sync checkpoint.
    PrepareNative,
    /// Post-preparation, pre-step checkpoint inside `Tick`.
    /// Consumers may observe native/query state here. This ordering alone is not
    /// a closure attestation: all external producers must precede it, and the
    /// application must validate complete inventories and increment its sync-pass
    /// serial only after that validation. No physics step has run yet.
    NativeSynchronized,
    /// Handle pickups, then advance native physics and the character controller.
    Step,
    /// Copy native poses to ECS transforms outside the fixed simulation schedule.
    Writeback,
}

/// Ordered sub-phases of [`AhoyBox3dSystems::Step`]. No validation or gating is
/// installed by default. Applications can gate the complete `Physics` set after
/// independently validating control mutations in `PrePhysicsValidation`.
#[derive(SystemSet, Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum AhoyBox3dStepSystems {
    /// Pickup input, hold targets, forces, and constraint lifecycle writes.
    ControlMutation,
    /// Explicit deferred-command flush after control mutations.
    FlushControl,
    /// Scheduling opportunity after control writes, before physics. This set
    /// supplies no closure proof, simulation eligibility, or readiness decision.
    PrePhysicsValidation,
    /// Native step, KCC, look, and KCC impulses. Gate this entire set together.
    Physics,
}

/// Settings for Ahoy's lightweight Box3D runtime.
#[derive(Clone, Copy, Debug, PartialEq, Resource)]
pub struct AhoyBox3dConfig {
    pub gravity: Vec3,
    pub sub_steps: i32,
}

impl Default for AhoyBox3dConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.8, 0.0),
            sub_steps: 4,
        }
    }
}

/// Rigid body mode for Ahoy's lightweight Box3D runtime.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Box3dBodyType {
    Static,
    Kinematic,
    Dynamic,
}

impl From<Box3dBodyType> for box3d::BodyType {
    fn from(value: Box3dBodyType) -> Self {
        match value {
            Box3dBodyType::Static => Self::Static,
            Box3dBodyType::Kinematic => Self::Kinematic,
            Box3dBodyType::Dynamic => Self::Dynamic,
        }
    }
}

/// Body component for Ahoy's lightweight Box3D runtime.
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct AhoyBox3dBody {
    pub body_type: Box3dBodyType,
    pub linear_damping: f32,
    pub angular_damping: f32,
}

impl AhoyBox3dBody {
    pub const STATIC: Self = Self::new(Box3dBodyType::Static);
    pub const KINEMATIC: Self = Self::new(Box3dBodyType::Kinematic);
    pub const DYNAMIC: Self = Self::new(Box3dBodyType::Dynamic);

    pub const fn new(body_type: Box3dBodyType) -> Self {
        Self {
            body_type,
            linear_damping: 0.0,
            angular_damping: 0.0,
        }
    }
}

/// Collider shape for Ahoy's lightweight Box3D runtime.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Box3dColliderShape {
    Cuboid {
        half_extents: Vec3,
    },
    CuboidAt {
        half_extents: Vec3,
        translation: Vec3,
        rotation: Quat,
    },
    Sphere {
        radius: f32,
    },
}

/// Collider component for Ahoy's lightweight Box3D runtime.
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct AhoyBox3dCollider {
    pub shape: Box3dColliderShape,
    pub density: f32,
    pub friction: f32,
    pub sensor: bool,
}

impl AhoyBox3dCollider {
    pub const fn cuboid(half_extents: Vec3) -> Self {
        Self {
            shape: Box3dColliderShape::Cuboid { half_extents },
            density: 1.0,
            friction: 0.6,
            sensor: false,
        }
    }

    pub fn cuboid_from_size(size: Vec3) -> Self {
        Self::cuboid(size * 0.5)
    }

    pub const fn cuboid_at(half_extents: Vec3, translation: Vec3, rotation: Quat) -> Self {
        Self {
            shape: Box3dColliderShape::CuboidAt {
                half_extents,
                translation,
                rotation,
            },
            density: 1.0,
            friction: 0.6,
            sensor: false,
        }
    }

    pub const fn sphere(radius: f32) -> Self {
        Self {
            shape: Box3dColliderShape::Sphere { radius },
            density: 1.0,
            friction: 0.6,
            sensor: false,
        }
    }

    pub const fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    pub const fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub const fn sensor(mut self) -> Self {
        self.sensor = true;
        self
    }
}

/// Linear and angular velocity synced to and from Box3D.
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct AhoyBox3dVelocity {
    pub linear: Vec3,
    pub angular: Vec3,
}

impl AhoyBox3dVelocity {
    pub const fn linear(linear: Vec3) -> Self {
        Self {
            linear,
            angular: Vec3::ZERO,
        }
    }
}

/// Non-solid oriented cuboid water volume used by the Box3D controller.
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[require(Transform)]
pub struct Box3dWater {
    pub half_extents: Vec3,
    pub speed: f32,
}

impl Box3dWater {
    pub const fn cuboid(half_extents: Vec3) -> Self {
        Self {
            half_extents,
            speed: f32::MAX,
        }
    }
}

/// Non-solid oriented cuboid ladder volume used by the Box3D controller.
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[require(Transform)]
pub struct Box3dLadder {
    pub half_extents: Vec3,
}

impl Box3dLadder {
    pub const fn cuboid(half_extents: Vec3) -> Self {
        Self { half_extents }
    }
}

/// Native Box3D body handle for an entity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Component)]
pub struct AhoyBox3dNativeBody {
    pub id: box3d::BodyId,
}

/// Native Box3D shape handle for an entity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Component)]
pub struct AhoyBox3dShape {
    pub id: box3d::ShapeId,
}

/// Source-style pickup actor for dynamic Box3D bodies.
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[require(Transform, CharacterLook, Box3dHoldPassage)]
pub struct Box3dPickupActor {
    pub prop_filter: box3d::QueryFilter,
    pub max_distance: f32,
    pub preferred_distance: f32,
    pub hold_hz: f32,
    pub max_hold_acceleration: f32,
    pub hold_angular_damping: f32,
    pub max_hold_angular_speed: f32,
    pub throw_speed: f32,
    pub max_prop_mass: f32,
}

impl Default for Box3dPickupActor {
    fn default() -> Self {
        Self {
            prop_filter: box3d::QueryFilter::default(),
            max_distance: 3.0,
            preferred_distance: 1.0,
            hold_hz: 12.0,
            max_hold_acceleration: 80.0,
            hold_angular_damping: 6.0,
            max_hold_angular_speed: 20.0,
            throw_speed: 12.0,
            max_prop_mass: 1000.0,
        }
    }
}

/// Body currently held by a [`Box3dPickupActor`].
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct Box3dHolding {
    pub body: Entity,
    pub local_point: Vec3,
}

/// A rigid motion a [`Box3dPickupActor`]'s grab goes through, such as a
/// portal's: the game supplies it, and the pickup treats the actor as if
/// its eye and look were mapped by it. The default (no aim, an identity
/// hold) is the plain pickup.
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct Box3dHoldPassage {
    /// Where this tick's grab ray goes through: the motion, and how far
    /// from the eye along the look the ray reaches it. A `Pull` then casts
    /// from there on, mapped by the motion, for the rest of the reach.
    pub aim: Option<(Transform, f32)>,
    /// The motion the held body is seen through: the hold pulls it toward
    /// the mapped look and a throw goes along it. A `Pull` sets it from
    /// `aim`, `Drop` and `Throw` put it back to the identity, and the game
    /// changes it when the body or the actor goes through.
    pub hold: Transform,
}

impl Default for Box3dHoldPassage {
    fn default() -> Self {
        Self {
            aim: None,
            hold: Transform::IDENTITY,
        }
    }
}

/// The ray a `Pull` casts for an actor with its eye at `eye` looking along
/// `forward`: its start, its direction and how far it reaches. Straight
/// from the eye out to `max_distance`, or, through `aim` (see
/// [`Box3dHoldPassage::aim`]), from where it comes out of the motion, for
/// the reach left. Public so a game can cast the very same ray.
pub fn box3d_pickup_ray(
    actor: &Box3dPickupActor,
    eye: Vec3,
    forward: Vec3,
    aim: Option<(Transform, f32)>,
) -> (Vec3, Vec3, f32) {
    let reach = actor.max_distance.max(0.0);
    match aim {
        None => (eye, forward, reach),
        Some((passage, skip)) => (
            passage.transform_point(eye + forward * skip),
            passage.rotation * forward,
            (reach - skip).max(0.0),
        ),
    }
}

/// Opts an articulated body into solver-joint pickup behavior.
#[derive(Clone, Copy, Debug, Default, Component)]
pub struct Box3dArticulatedPickup {
    pub region: Box3dArticulatedPickupRegion,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Box3dArticulatedPickupRegion {
    #[default]
    Pelvis,
    Torso,
    Head,
    UpperArm,
    ForearmHand,
    Thigh,
    Shin,
    Foot,
}

/// Inspector-tunable solver settings for articulated (ragdoll) pickups.
/// Changes take effect the next time a body is grabbed.
#[derive(Clone, Copy, Debug, Reflect, Resource)]
#[reflect(Resource)]
pub struct Box3dArticulatedPickupConfig {
    /// Spring responsiveness. Lower values feel softer and lag farther behind.
    pub spring_hz: f32,
    /// Spring damping: 1.0 is critically damped; lower values add bounce.
    pub damping_ratio: f32,
    /// Maximum pull force in newtons. Increase this if distal limbs cannot lift the ragdoll.
    pub max_force: f32,
    pub pelvis_spring_hz_scale: f32,
    pub torso_spring_hz_scale: f32,
    pub head_spring_hz_scale: f32,
    pub upper_arm_spring_hz_scale: f32,
    pub forearm_hand_spring_hz_scale: f32,
    pub thigh_spring_hz_scale: f32,
    pub shin_spring_hz_scale: f32,
    pub foot_spring_hz_scale: f32,
    pub pelvis_force_scale: f32,
    pub torso_force_scale: f32,
    pub head_force_scale: f32,
    pub upper_arm_force_scale: f32,
    pub forearm_hand_force_scale: f32,
    pub thigh_force_scale: f32,
    pub shin_force_scale: f32,
    pub foot_force_scale: f32,
}

impl Default for Box3dArticulatedPickupConfig {
    fn default() -> Self {
        Self {
            spring_hz: 3.0,
            damping_ratio: 1.0,
            max_force: 2_500.0,
            pelvis_spring_hz_scale: 1.0,
            torso_spring_hz_scale: 1.0,
            head_spring_hz_scale: 1.0,
            upper_arm_spring_hz_scale: 4.0,
            forearm_hand_spring_hz_scale: 6.0,
            thigh_spring_hz_scale: 2.0,
            shin_spring_hz_scale: 2.0,
            foot_spring_hz_scale: 2.0,
            pelvis_force_scale: 1.0,
            torso_force_scale: 1.0,
            head_force_scale: 1.25,
            upper_arm_force_scale: 6.0,
            forearm_hand_force_scale: 7.0,
            thigh_force_scale: 1.25,
            shin_force_scale: 5.0,
            foot_force_scale: 3.5,
        }
    }
}

impl Box3dArticulatedPickupConfig {
    fn spring_hz_scale(&self, region: Box3dArticulatedPickupRegion) -> f32 {
        match region {
            Box3dArticulatedPickupRegion::Pelvis => self.pelvis_spring_hz_scale,
            Box3dArticulatedPickupRegion::Torso => self.torso_spring_hz_scale,
            Box3dArticulatedPickupRegion::Head => self.head_spring_hz_scale,
            Box3dArticulatedPickupRegion::UpperArm => self.upper_arm_spring_hz_scale,
            Box3dArticulatedPickupRegion::ForearmHand => self.forearm_hand_spring_hz_scale,
            Box3dArticulatedPickupRegion::Thigh => self.thigh_spring_hz_scale,
            Box3dArticulatedPickupRegion::Shin => self.shin_spring_hz_scale,
            Box3dArticulatedPickupRegion::Foot => self.foot_spring_hz_scale,
        }
        .max(0.0)
    }

    fn force_scale(&self, region: Box3dArticulatedPickupRegion) -> f32 {
        match region {
            Box3dArticulatedPickupRegion::Pelvis => self.pelvis_force_scale,
            Box3dArticulatedPickupRegion::Torso => self.torso_force_scale,
            Box3dArticulatedPickupRegion::Head => self.head_force_scale,
            Box3dArticulatedPickupRegion::UpperArm => self.upper_arm_force_scale,
            Box3dArticulatedPickupRegion::ForearmHand => self.forearm_hand_force_scale,
            Box3dArticulatedPickupRegion::Thigh => self.thigh_force_scale,
            Box3dArticulatedPickupRegion::Shin => self.shin_force_scale,
            Box3dArticulatedPickupRegion::Foot => self.foot_force_scale,
        }
        .max(0.0)
    }
}

const MAX_PICKUP_CONSTRAINTS: usize = 32;

/// A bounded ownership claim published only by the native pickup constructor.
/// Native settings must still be read independently before accepting the claim.
#[derive(Clone, Copy, Debug)]
pub struct Box3dPickupConstraintClaim {
    actor: Entity,
    held_entity: Entity,
    serial: u64,
    submitted: box3d::DistanceJointSnapshot,
    joint: box3d::JointId,
}

impl Box3dPickupConstraintClaim {
    pub fn actor(&self) -> Entity {
        self.actor
    }
    pub fn held_entity(&self) -> Entity {
        self.held_entity
    }
    pub fn serial(&self) -> u64 {
        self.serial
    }
    pub fn submitted(&self) -> box3d::DistanceJointSnapshot {
        self.submitted
    }
    pub fn joint(&self) -> box3d::JointId {
        self.joint
    }

    fn planned(
        actor: Entity,
        held_entity: Entity,
        serial: u64,
        world: box3d::WorldId,
        target: box3d::BodyId,
        held: box3d::BodyId,
        joint: box3d::JointId,
        def: &box3d::DistanceJointDef<'_, '_>,
    ) -> Self {
        Self {
            actor,
            held_entity,
            serial,
            joint,
            submitted: box3d::DistanceJointSnapshot {
                world,
                body_a: target,
                body_b: held,
                local_frame_a: def.base.local_frame_a,
                local_frame_b: def.base.local_frame_b,
                collide_connected: def.base.collide_connected,
                constraint_hertz: def.base.constraint_hertz,
                constraint_damping_ratio: def.base.constraint_damping_ratio,
                force_threshold: def.base.force_threshold,
                torque_threshold: def.base.torque_threshold,
                length: def.length,
                enable_spring: def.enable_spring,
                lower_spring_force: def.lower_spring_force,
                upper_spring_force: def.upper_spring_force,
                hertz: def.hertz,
                damping_ratio: def.damping_ratio,
                enable_limit: def.enable_limit,
                min_length: def.min_length,
                max_length: def.max_length,
                enable_motor: def.enable_motor,
                max_motor_force: def.max_motor_force,
                motor_speed: def.motor_speed,
            },
        }
    }
}

/// Pickup ownership could not be bounded or retired exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Box3dPickupConstraintError {
    Capacity,
    SerialExhausted,
    MissingRuntime,
    RetirementBlocked,
}
impl std::fmt::Display for Box3dPickupConstraintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pickup constraint ownership: {self:?}")
    }
}
impl std::error::Error for Box3dPickupConstraintError {}

#[derive(Default, Resource)]
struct Box3dPickupConstraints {
    records: HashMap<Entity, Box3dPickupConstraintClaim>,
    blocked: HashSet<Entity>,
    serial: u64,
}

/// Return immutable constructor claims, not native evidence or readiness.
/// Capacity is checked before collecting. Failed retirements remain visible.
pub fn box3d_pickup_constraint_claims(
    world: &World,
    limit: usize,
) -> Result<Vec<Box3dPickupConstraintClaim>, Box3dPickupConstraintError> {
    let Some(constraints) = world.get_resource::<Box3dPickupConstraints>() else {
        return Err(Box3dPickupConstraintError::RetirementBlocked);
    };
    if !constraints.blocked.is_empty() {
        return Err(Box3dPickupConstraintError::RetirementBlocked);
    }
    if constraints.records.len() > limit || constraints.records.len() > MAX_PICKUP_CONSTRAINTS {
        return Err(Box3dPickupConstraintError::Capacity);
    }
    let mut claims: Vec<_> = constraints.records.values().copied().collect();
    claims.sort_unstable_by_key(|claim| claim.serial);
    Ok(claims)
}

fn pickup_recipe_matches(a: box3d::DistanceJointSnapshot, b: box3d::DistanceJointSnapshot) -> bool {
    a.world == b.world
        && a.body_a == b.body_a
        && a.body_b == b.body_b
        && a.local_frame_a == b.local_frame_a
        && a.local_frame_b == b.local_frame_b
        && a.collide_connected == b.collide_connected
        && a.constraint_hertz == b.constraint_hertz
        && a.constraint_damping_ratio == b.constraint_damping_ratio
        && a.force_threshold == b.force_threshold
        && a.torque_threshold == b.torque_threshold
        && a.length == b.length
        && a.enable_spring == b.enable_spring
        && a.lower_spring_force == b.lower_spring_force
        && a.upper_spring_force == b.upper_spring_force
        && a.hertz == b.hertz
        && a.damping_ratio == b.damping_ratio
        && a.enable_limit == b.enable_limit
        && a.min_length == b.min_length
        && a.max_length == b.max_length
        && a.enable_motor == b.enable_motor
        && a.max_motor_force == b.max_motor_force
        && a.motor_speed == b.motor_speed
}

impl Box3dPickupConstraints {
    fn reserve_serial(&mut self) -> Result<u64, Box3dPickupConstraintError> {
        if !self.blocked.is_empty() {
            return Err(Box3dPickupConstraintError::RetirementBlocked);
        }
        if self.records.len() >= MAX_PICKUP_CONSTRAINTS {
            return Err(Box3dPickupConstraintError::Capacity);
        }
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or(Box3dPickupConstraintError::SerialExhausted)?;
        Ok(self.serial)
    }

    fn graph_current(claim: &Box3dPickupConstraintClaim, runtime: &Box3dRuntime) -> bool {
        let expected = claim.submitted;
        if runtime.world().id() != expected.world
            || !expected.body_a.is_valid()
            || expected.body_a.body_type() != box3d::BodyType::Kinematic
            || runtime.body_entity(expected.body_a).is_some()
        {
            return false;
        }
        let Some(target) = expected.body_a.in_world(runtime.world()) else {
            return false;
        };
        target.shape_count() == 0
            && expected
                .body_a
                .joint_ids_bounded(1)
                .is_ok_and(|ids| ids == [claim.joint])
            && claim
                .joint
                .distance_snapshot()
                .is_ok_and(|actual| pickup_recipe_matches(expected, actual))
    }

    /// Never destroy a mismatching graph or discard its ownership record.
    fn retire(
        &mut self,
        actor: Entity,
        runtime: &Box3dRuntime,
    ) -> Result<(), Box3dPickupConstraintError> {
        let Some(claim) = self.records.get(&actor).copied() else {
            return Ok(());
        };
        let target = claim.submitted.body_a;
        let result = (|| {
            if !target.is_valid() && !claim.joint.is_valid() {
                return Ok(());
            }
            if runtime.world().id() != claim.submitted.world
                || !target.is_valid()
                || target.body_type() != box3d::BodyType::Kinematic
                || runtime.body_entity(target).is_some()
            {
                return Err(Box3dPickupConstraintError::RetirementBlocked);
            }
            let body = target
                .in_world(runtime.world())
                .ok_or(Box3dPickupConstraintError::RetirementBlocked)?;
            if body.shape_count() != 0 {
                return Err(Box3dPickupConstraintError::RetirementBlocked);
            }
            let attached = target
                .joint_ids_bounded(1)
                .map_err(|_| Box3dPickupConstraintError::RetirementBlocked)?;
            if claim.joint.is_valid() {
                if !Self::graph_current(&claim, runtime) {
                    return Err(Box3dPickupConstraintError::RetirementBlocked);
                }
            } else if !attached.is_empty() {
                return Err(Box3dPickupConstraintError::RetirementBlocked);
            }
            target.destroy();
            if target.is_valid() || claim.joint.is_valid() {
                return Err(Box3dPickupConstraintError::RetirementBlocked);
            }
            Ok(())
        })();
        if result.is_ok() {
            self.records.remove(&actor);
            self.blocked.remove(&actor);
        } else {
            self.blocked.insert(actor);
        }
        result
    }
}

fn clear_pickup_holding(world: &mut World, actor: Entity) {
    if let Ok(mut entity) = world.get_entity_mut(actor) {
        entity.remove::<Box3dHolding>();
        if let Some(mut state) = entity.get_mut::<Box3dCharacterControllerState>() {
            state.held_body = None;
        }
        if let Some(mut passage) = entity.get_mut::<Box3dHoldPassage>() {
            passage.hold = Transform::IDENTITY;
        }
    }
}

/// Retire native pickup targets before replacing the runtime. On failure the
/// caller must retain the old runtime; the ownership record is not discarded.
pub fn clear_box3d_pickup_constraints(world: &mut World) -> Result<(), Box3dPickupConstraintError> {
    if !world.contains_resource::<Box3dPickupConstraints>() {
        return Ok(());
    }
    world.resource_scope(|world, mut constraints: Mut<Box3dPickupConstraints>| {
        if constraints.records.is_empty() {
            return Ok(());
        }
        let runtime = world
            .get_non_send::<Box3dRuntime>()
            .ok_or(Box3dPickupConstraintError::MissingRuntime)?;
        let mut actors: Vec<_> = constraints
            .records
            .values()
            .map(|claim| (claim.serial, claim.actor))
            .collect();
        actors.sort_unstable_by_key(|(serial, _)| *serial);
        let mut result = Ok(());
        let mut retired = Vec::new();
        for (_, actor) in actors {
            match constraints.retire(actor, runtime) {
                Ok(()) => retired.push(actor),
                Err(error) => result = Err(error),
            }
        }
        for actor in retired {
            clear_pickup_holding(world, actor);
        }
        result
    })
}

/// Release one actor's owned target and joint without changing held body motion.
pub fn release_box3d_pickup_actor(
    world: &mut World,
    actor: Entity,
) -> Result<(), Box3dPickupConstraintError> {
    if world.contains_resource::<Box3dPickupConstraints>() {
        world.resource_scope(|world, mut constraints: Mut<Box3dPickupConstraints>| {
            if !constraints.records.contains_key(&actor) {
                return Ok(());
            }
            let runtime = world
                .get_non_send::<Box3dRuntime>()
                .ok_or(Box3dPickupConstraintError::MissingRuntime)?;
            constraints.retire(actor, runtime)
        })?;
    }
    clear_pickup_holding(world, actor);
    Ok(())
}

/// Debug points for the active pickup ray and spring target.
#[derive(Clone, Copy, Debug, Default, Resource)]
pub struct Box3dPickupDebugState {
    pub hit_point: Option<Vec3>,
    pub target_point: Option<Vec3>,
}

/// Prevents direct enhanced-input pickup events when another input source drives this actor.
#[derive(Clone, Copy, Debug, Default, Component)]
pub struct Box3dPickupInputExternallyDriven;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Box3dPickupAction {
    Pull,
    Drop,
    Throw,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Message)]
pub struct Box3dPickupInput {
    pub action: Box3dPickupAction,
    pub actor: Entity,
}

/// Source-style kinematic character controller backed by Box3D shape casts.
#[derive(Clone, Copy, Debug, PartialEq, Component, Reflect)]
#[reflect(Component)]
#[require(
    AccumulatedInput,
    Box3dCharacterControllerState,
    CharacterControllerOutput,
    WaterState,
    Transform,
    CharacterLook
)]
pub struct Box3dCharacterController {
    pub height: f32,
    pub crouch_height: f32,
    pub radius: f32,
    pub view_height: f32,
    pub crouch_view_height: f32,
    pub crouch_speed_scale: f32,
    pub ground_distance: f32,
    pub min_walk_cos: f32,
    pub stop_speed: f32,
    pub friction_hz: f32,
    pub acceleration_hz: f32,
    pub air_acceleration_hz: f32,
    pub water_acceleration_hz: f32,
    pub water_slowdown: f32,
    pub water_gravity: f32,
    pub gravity: f32,
    pub speed: f32,
    pub air_speed: f32,
    pub max_speed: f32,
    pub max_air_wish_speed: f32,
    pub jump_height: f32,
    pub air_friction: f32,
    pub tac_power: f32,
    pub tac_jump_factor: f32,
    pub tac_input_buffer: Duration,
    pub max_tac_cos: f32,
    pub tac_cooldown: Duration,
    pub mantle_input_buffer: Duration,
    pub climbdown_input_buffer: Duration,
    pub mantle_height: f32,
    pub mantle_speed: f32,
    pub min_mantle_cos: f32,
    pub min_mantle_ledge_space: f32,
    pub min_ledge_grab_space: Vec3,
    pub max_ledge_grab_distance: f32,
    pub climb_pull_up_height: f32,
    pub climb_reverse_sin: f32,
    pub climb_sensitivity: f32,
    pub ledge_jump_power: f32,
    pub ledge_jump_factor: f32,
    pub crane_input_buffer: Duration,
    pub crane_height: f32,
    pub crane_speed: f32,
    pub min_crane_cos: f32,
    pub min_crane_ledge_space: f32,
    pub jump_crane_chain_time: Duration,
    pub unground_speed: f32,
    pub coyote_time: Duration,
    pub jump_input_buffer: Duration,
    pub skin_width: f32,
    pub max_slides: usize,
    pub push_mass: f32,
    pub step_size: f32,
    pub step_down_detection_distance: f32,
    pub min_step_ledge_space: f32,
}

/// Stable simulation ordering key for operations shared by multiple character controllers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Component)]
pub struct Box3dCharacterControllerOrder(pub u64);

impl Default for Box3dCharacterController {
    fn default() -> Self {
        Self::from(CharacterController::default())
    }
}

impl From<CharacterController> for Box3dCharacterController {
    fn from(value: CharacterController) -> Self {
        Self {
            height: 1.8,
            crouch_height: value.crouch_height,
            radius: 0.7,
            view_height: value.standing_view_height,
            crouch_view_height: value.crouch_view_height,
            crouch_speed_scale: value.crouch_speed_scale,
            ground_distance: value.ground_distance,
            min_walk_cos: value.min_walk_cos,
            stop_speed: value.stop_speed,
            friction_hz: value.friction_hz,
            acceleration_hz: value.acceleration_hz,
            air_acceleration_hz: value.air_acceleration_hz,
            water_acceleration_hz: value.water_acceleration_hz,
            water_slowdown: value.water_slowdown,
            water_gravity: value.water_gravity,
            gravity: value.gravity,
            speed: value.speed,
            air_speed: value.air_speed,
            max_speed: value.max_speed,
            max_air_wish_speed: value.max_air_wish_speed,
            jump_height: value.jump_height,
            air_friction: 0.0,
            tac_power: value.tac_power,
            tac_jump_factor: value.tac_jump_factor,
            tac_input_buffer: value.tac_input_buffer,
            max_tac_cos: value.max_tac_cos,
            tac_cooldown: value.tac_cooldown,
            mantle_input_buffer: value.mantle_input_buffer,
            climbdown_input_buffer: value.climbdown_input_buffer,
            mantle_height: value.mantle_height,
            mantle_speed: value.mantle_speed,
            min_mantle_cos: value.min_mantle_cos,
            min_mantle_ledge_space: value.min_mantle_ledge_space,
            min_ledge_grab_space: value.min_ledge_grab_space.half_size * 2.0,
            max_ledge_grab_distance: value.max_ledge_grab_distance,
            climb_pull_up_height: value.climb_pull_up_height,
            climb_reverse_sin: value.climb_reverse_sin,
            climb_sensitivity: value.climb_sensitivity,
            ledge_jump_power: value.ledge_jump_power,
            ledge_jump_factor: value.ledge_jump_factor,
            crane_input_buffer: value.crane_input_buffer,
            crane_height: value.crane_height,
            crane_speed: value.crane_speed,
            min_crane_cos: value.min_crane_cos,
            min_crane_ledge_space: value.min_crane_ledge_space,
            jump_crane_chain_time: value.jump_crane_chain_time,
            unground_speed: value.unground_speed,
            coyote_time: value.coyote_time,
            jump_input_buffer: value.jump_input_buffer,
            skin_width: value.move_and_slide.skin_width,
            max_slides: value.move_and_slide.max_planes,
            push_mass: 80.0,
            step_size: value.step_size,
            step_down_detection_distance: value.step_down_detection_distance,
            min_step_ledge_space: value.min_step_ledge_space,
        }
    }
}

/// Runtime state for [`Box3dCharacterController`].
#[derive(Clone, Debug, PartialEq, Component, Reflect)]
#[reflect(Component)]
pub struct Box3dCharacterControllerState {
    pub noclip: bool,
    pub velocity: Vec3,
    pub platform_velocity: Vec3,
    pub platform_angular_velocity: Vec3,
    pub platform_velocity_inherited: bool,
    pub grounded: Option<Box3dCastHit>,
    pub crouching: bool,
    pub tac_velocity: f32,
    pub crane_height_left: Option<f32>,
    pub mantle: Option<Box3dMantleState>,
    pub last_ground: Stopwatch,
    pub last_tac: Stopwatch,
    pub last_step_up: Stopwatch,
    pub last_step_down: Stopwatch,
    pub held_body: Option<Entity>,
}

impl Default for Box3dCharacterControllerState {
    fn default() -> Self {
        let mut last_ground = Stopwatch::new();
        last_ground.set_elapsed(Duration::MAX);
        Self {
            noclip: false,
            velocity: Vec3::ZERO,
            platform_velocity: Vec3::ZERO,
            platform_angular_velocity: Vec3::ZERO,
            platform_velocity_inherited: false,
            grounded: None,
            crouching: false,
            tac_velocity: 0.0,
            crane_height_left: None,
            mantle: None,
            last_ground,
            last_tac: max_stopwatch(),
            last_step_up: max_stopwatch(),
            last_step_down: max_stopwatch(),
            held_body: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub struct Box3dMantleState {
    pub wall_normal: Dir3,
    pub ledge_position: Vec3,
    pub wall_entity: Entity,
    pub target_position: Vec3,
    pub speed: f32,
    pub automatic: bool,
}

/// Hit data produced by Box3D character casts.
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub struct Box3dCastHit {
    pub entity: Option<Entity>,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub collision_distance: f32,
}

fn max_stopwatch() -> Stopwatch {
    let mut watch = Stopwatch::new();
    watch.set_elapsed(Duration::MAX);
    watch
}

/// Failure to inspect the complete pair of raw body-registration maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyRegistrationScanError {
    /// The combined raw map lengths overflow or exceed the supplied scan limit.
    CapacityExceeded,
}

/// Non-send runtime resource containing the native Box3D world.
pub struct Box3dRuntime {
    world: box3d::World,
    bodies: HashMap<Entity, box3d::BodyId>,
    shapes: HashMap<Entity, box3d::ShapeId>,
    shape_bodies: HashMap<Entity, Entity>,
    body_entities: HashMap<u64, Entity>,
    shape_entities: HashMap<u64, Entity>,
    // Declared after `world` so borrowed native geometry outlives world destruction.
    query_geometry: Vec<box3d::QueryGeometry>,
}

impl Box3dRuntime {
    pub fn new(config: AhoyBox3dConfig) -> Self {
        Self {
            world: box3d::World::new(to_box3d_vec3(config.gravity)),
            bodies: HashMap::default(),
            shapes: HashMap::default(),
            shape_bodies: HashMap::default(),
            body_entities: HashMap::default(),
            shape_entities: HashMap::default(),
            query_geometry: Vec::new(),
        }
    }

    pub fn world(&self) -> &box3d::World {
        &self.world
    }

    /// Immutable handles for externally registered bodies as well as Ahoy primitives.
    pub fn registered_bodies(&self) -> impl Iterator<Item = (Entity, box3d::BodyId)> + '_ {
        self.bodies.iter().map(|(entity, body)| (*entity, *body))
    }

    /// Checks that the selected entity/body pair is present in both body maps,
    /// with no other row in either map referring to that entity or full body ID.
    ///
    /// The combined raw map lengths are checked before inspecting any rows.
    /// Missing or conflicting registrations return `Ok(false)`. Comparisons use
    /// full entity and body IDs, including stale registrations, without native
    /// reads, allocation, or mutation. This proves selected body-table uniqueness
    /// only, not native liveness, global consistency, shape ownership, or recipes.
    pub fn has_unique_body_registration(
        &self,
        entity: Entity,
        body: box3d::BodyId,
        scan_limit: usize,
    ) -> Result<bool, BodyRegistrationScanError> {
        let rows = self
            .bodies
            .len()
            .checked_add(self.body_entities.len())
            .ok_or(BodyRegistrationScanError::CapacityExceeded)?;
        if rows > scan_limit {
            return Err(BodyRegistrationScanError::CapacityExceeded);
        }

        let mut forward_present = false;
        for (&registered_entity, &registered_body) in &self.bodies {
            if registered_entity == entity || registered_body == body {
                if registered_entity != entity || registered_body != body {
                    return Ok(false);
                }
                forward_present = true;
            }
        }
        let mut reverse_present = false;
        for (&registered_bits, &registered_entity) in &self.body_entities {
            if registered_bits == body.to_bits() || registered_entity == entity {
                if registered_bits != body.to_bits() || registered_entity != entity {
                    return Ok(false);
                }
                reverse_present = true;
            }
        }
        Ok(forward_present && reverse_present)
    }

    /// Own copied collision until after this runtime's native world has been destroyed.
    pub fn retain_query_geometry(&mut self, geometry: box3d::QueryGeometry) {
        self.query_geometry.push(geometry);
    }

    pub fn body(&self, entity: Entity) -> Option<box3d::BodyId> {
        self.bodies.get(&entity).copied()
    }

    pub fn shape(&self, entity: Entity) -> Option<box3d::ShapeId> {
        self.shapes.get(&entity).copied()
    }

    pub fn body_entity(&self, body: box3d::BodyId) -> Option<Entity> {
        self.body_entities.get(&body.to_bits()).copied()
    }

    pub fn shape_entity(&self, shape: box3d::ShapeId) -> Option<Entity> {
        self.shape_entities.get(&shape.to_bits()).copied()
    }

    pub fn body_entity_for_shape(&self, shape: box3d::ShapeId) -> Option<Entity> {
        let shape_entity = self.shape_entity(shape)?;
        self.body_entity_for_shape_entity(shape_entity)
    }

    pub fn body_entity_for_shape_entity(&self, shape_entity: Entity) -> Option<Entity> {
        self.shape_bodies.get(&shape_entity).copied()
    }

    /// Registers a native Box3D body created by an external integration.
    ///
    /// The caller remains responsible for destroying the native body and should
    /// call [`Self::unregister_body_id`] before doing so.
    pub fn register_body_id(&mut self, entity: Entity, body: box3d::BodyId) {
        self.bodies.insert(entity, body);
        self.body_entities.insert(body.to_bits(), entity);
    }

    /// Removes an externally-created native body from Ahoy's lookup tables.
    pub fn unregister_body_id(&mut self, entity: Entity, body: box3d::BodyId) {
        if self.bodies.get(&entity) == Some(&body) {
            self.bodies.remove(&entity);
        }
        if self.body_entities.get(&body.to_bits()) == Some(&entity) {
            self.body_entities.remove(&body.to_bits());
        }
        let shape_entities: HashSet<_> = self
            .shape_bodies
            .iter()
            .filter_map(|(shape_entity, owner)| (*owner == entity).then_some(*shape_entity))
            .collect();
        self.shape_entities
            .retain(|_, shape_entity| !shape_entities.contains(shape_entity));
        self.shape_bodies.retain(|_, owner| *owner != entity);
    }

    /// Registers a native Box3D shape created by an external integration.
    ///
    /// `shape_entity` is the ECS entity that should be reported by shape casts,
    /// while `body_entity` is the owning body entity. Multiple native shapes can
    /// map to the same pair, which supports compound colliders.
    pub fn register_shape_id(
        &mut self,
        shape_entity: Entity,
        body_entity: Entity,
        shape: box3d::ShapeId,
    ) {
        self.shape_entities.insert(shape.to_bits(), shape_entity);
        self.shape_bodies.insert(shape_entity, body_entity);
    }

    /// Removes an externally-created native shape from Ahoy's lookup tables.
    pub fn unregister_shape_id(&mut self, shape_entity: Entity, shape: box3d::ShapeId) {
        if self.shape_entities.get(&shape.to_bits()) == Some(&shape_entity) {
            self.shape_entities.remove(&shape.to_bits());
        }
        if !self
            .shape_entities
            .values()
            .any(|remaining_shape_entity| *remaining_shape_entity == shape_entity)
        {
            self.shape_bodies.remove(&shape_entity);
        }
    }

    fn remove_shape(&mut self, entity: Entity, destroy: bool) {
        if let Some(shape) = self.shapes.remove(&entity) {
            self.shape_entities.remove(&shape.to_bits());
            if destroy && shape.is_valid() {
                shape.destroy(true);
            }
        }
        self.shape_bodies.remove(&entity);
    }

    fn remove_body(&mut self, entity: Entity) {
        let shape_entities = self.shapes_for_body(entity);
        for shape_entity in shape_entities {
            self.remove_shape(shape_entity, false);
        }
        if let Some(body) = self.bodies.remove(&entity) {
            self.body_entities.remove(&body.to_bits());
            if body.is_valid() {
                body.destroy();
            }
        }
    }

    fn shapes_for_body(&self, body_entity: Entity) -> Vec<Entity> {
        let mut shapes: Vec<_> = self
            .shape_bodies
            .iter()
            .filter_map(|(shape_entity, owner)| (*owner == body_entity).then_some(*shape_entity))
            .collect();
        shapes.sort_by_key(|entity| entity.to_bits());
        shapes
    }
}

impl Drop for Box3dRuntime {
    fn drop(&mut self) {
        for (_, body) in self.bodies.drain() {
            if body.is_valid() {
                body.destroy();
            }
        }
    }
}

fn cleanup_box3d_shapes(
    mut runtime: NonSendMut<Box3dRuntime>,
    mut removed_shapes: RemovedComponents<AhoyBox3dShape>,
) {
    let mut removed: Vec<_> = removed_shapes.read().collect();
    removed.sort_by_key(|entity| entity.to_bits());
    for entity in removed {
        runtime.remove_shape(entity, true);
    }
}

fn cleanup_box3d_bodies(
    mut runtime: NonSendMut<Box3dRuntime>,
    mut removed_bodies: RemovedComponents<AhoyBox3dNativeBody>,
) {
    let mut removed: Vec<_> = removed_bodies.read().collect();
    removed.sort_by_key(|entity| entity.to_bits());
    for entity in removed {
        runtime.remove_body(entity);
    }
}

#[allow(clippy::type_complexity)]
fn create_box3d_bodies(
    mut commands: Commands,
    mut runtime: NonSendMut<Box3dRuntime>,
    bodies: Query<
        (
            Entity,
            &AhoyBox3dBody,
            Option<&Transform>,
            Option<&AhoyBox3dVelocity>,
        ),
        Without<AhoyBox3dNativeBody>,
    >,
) {
    let mut bodies: Vec<_> = bodies.iter().collect();
    bodies.sort_by_key(|(entity, ..)| entity.to_bits());
    for (entity, body, transform, velocity) in bodies {
        let transform = transform.copied().unwrap_or_default();
        let native_body = runtime.world.create_body(box3d::BodyDef {
            body_type: body.body_type.into(),
            position: to_box3d_vec3(transform.translation),
            rotation: to_box3d_quat(transform.rotation),
            linear_velocity: velocity
                .map(|v| to_box3d_vec3(v.linear))
                .unwrap_or_default(),
            angular_velocity: velocity
                .map(|v| to_box3d_vec3(v.angular))
                .unwrap_or_default(),
            linear_damping: body.linear_damping,
            angular_damping: body.angular_damping,
            user_data: entity.to_bits() as usize,
            ..box3d::BodyDef::default()
        });
        let body_id = native_body.id();
        std::mem::forget(native_body);

        runtime.bodies.insert(entity, body_id);
        runtime.body_entities.insert(body_id.to_bits(), entity);
        commands
            .entity(entity)
            .insert(AhoyBox3dNativeBody { id: body_id });
    }
}

fn create_box3d_shapes(
    mut commands: Commands,
    mut runtime: NonSendMut<Box3dRuntime>,
    colliders: Query<(Entity, &AhoyBox3dCollider, &AhoyBox3dNativeBody), Without<AhoyBox3dShape>>,
) {
    let mut colliders: Vec<_> = colliders.iter().collect();
    colliders.sort_by_key(|(entity, ..)| entity.to_bits());
    for (entity, collider, body) in colliders {
        let mut def = box3d::ShapeDef::default();
        def.density = collider.density;
        def.friction = collider.friction;
        def.is_sensor = collider.sensor;

        let body = body.id;
        let shape = match collider.shape {
            Box3dColliderShape::Cuboid { half_extents } => {
                body.create_box(to_box3d_vec3(half_extents), def)
            }
            Box3dColliderShape::CuboidAt {
                half_extents,
                translation,
                rotation,
            } => body.create_transformed_box(
                to_box3d_vec3(half_extents),
                box3d::Transform {
                    p: to_box3d_vec3(translation),
                    q: to_box3d_quat(rotation),
                },
                def,
            ),
            Box3dColliderShape::Sphere { radius } => {
                body.create_sphere(box3d::Vec3::ZERO, radius, def)
            }
        };
        let shape_id = shape;

        runtime.shapes.insert(entity, shape_id);
        runtime.shape_bodies.insert(entity, entity);
        runtime.shape_entities.insert(shape_id.to_bits(), entity);
        commands
            .entity(entity)
            .insert(AhoyBox3dShape { id: shape_id });
    }
}

fn sync_box3d_body_changes(
    bodies: Query<
        (&AhoyBox3dBody, &Transform, &AhoyBox3dNativeBody),
        Or<(Changed<AhoyBox3dBody>, Changed<Transform>)>,
    >,
) {
    for (body, transform, native_body) in &bodies {
        native_body.id.set_body_type(body.body_type.into());
        native_body.id.set_transform(
            to_box3d_vec3(transform.translation),
            to_box3d_quat(transform.rotation),
        );
        native_body.id.set_linear_damping(body.linear_damping);
        native_body.id.set_angular_damping(body.angular_damping);
    }
}

fn sync_box3d_velocity_changes(
    velocities: Query<(&AhoyBox3dVelocity, &AhoyBox3dNativeBody), Changed<AhoyBox3dVelocity>>,
) {
    for (velocity, native_body) in &velocities {
        native_body
            .id
            .set_linear_velocity(to_box3d_vec3(velocity.linear));
        native_body
            .id
            .set_angular_velocity(to_box3d_vec3(velocity.angular));
    }
}

fn handle_box3d_pickup_input(
    mut commands: Commands,
    runtime: NonSend<Box3dRuntime>,
    mut constraints: ResMut<Box3dPickupConstraints>,
    articulated_config: Res<Box3dArticulatedPickupConfig>,
    articulated_bodies: Query<&Box3dArticulatedPickup>,
    mut inputs: MessageReader<Box3dPickupInput>,
    mut actors: Query<(
        &mut Box3dPickupActor,
        &Transform,
        &CharacterLook,
        &Box3dCharacterController,
        &mut Box3dCharacterControllerState,
        Option<&Box3dHolding>,
        Option<&mut Box3dHoldPassage>,
    )>,
    mut debug: ResMut<Box3dPickupDebugState>,
) {
    for input in inputs.read() {
        match input.action {
            Box3dPickupAction::Pull => {
                let Ok((mut actor, transform, look, controller, mut state, holding, passage)) =
                    actors.get_mut(input.actor)
                else {
                    continue;
                };
                if state.noclip {
                    continue;
                }
                // Commands publish Holding later; synchronous state and ownership
                // also prevent repeated Pull messages from overwriting a target.
                if holding.is_some()
                    || state.held_body.is_some()
                    || constraints.records.contains_key(&input.actor)
                {
                    continue;
                }
                // Straight from the eye, or on through the game's passage.
                let aim = passage.as_deref().and_then(|passage| passage.aim);
                let (ray_origin, ray_direction, reach) = box3d_pickup_ray(
                    &actor,
                    box3d_pickup_eye_position(transform, controller, &state),
                    box3d_pickup_forward(look),
                    aim,
                );
                let Some((body_entity, hit_point)) = find_box3d_pickup_body_along(
                    &runtime,
                    &actor,
                    ray_origin,
                    ray_direction * reach,
                ) else {
                    continue;
                };
                let Some(body) = runtime.body(body_entity) else {
                    continue;
                };
                let Some(body_transform) = body.transform() else {
                    continue;
                };
                let body_position = from_box3d_vec3(body_transform.p);
                let body_rotation = from_box3d_quat(body_transform.q);
                let hit_point = from_box3d_vec3(hit_point);
                // Along the whole ray: through a passage, the part before it too.
                actor.preferred_distance =
                    aim.map_or(0.0, |(_, skip)| skip) + ray_origin.distance(hit_point);
                debug.hit_point = Some(hit_point);
                debug.target_point = Some(hit_point);
                if let Ok(articulated) = articulated_bodies.get(body_entity) {
                    let Ok(serial) = constraints.reserve_serial() else {
                        continue;
                    };
                    let Ok(target) = runtime
                        .world()
                        .try_create_body(box3d::BodyDef::kinematic_at(to_box3d_vec3(hit_point)))
                    else {
                        continue;
                    };
                    let target_id = target.id();
                    let Some(held_body) = body.in_world(runtime.world()) else {
                        continue;
                    };
                    let mut joint_def = box3d::DistanceJointDef::new(&target, &held_body);
                    joint_def.base.local_frame_a.p = box3d::Vec3::ZERO;
                    joint_def.base.local_frame_b.p =
                        to_box3d_vec3(body_rotation.inverse() * (hit_point - body_position));
                    joint_def.length = 0.0;
                    joint_def.enable_spring = true;
                    joint_def.hertz = articulated_config.spring_hz.max(0.0)
                        * articulated_config.spring_hz_scale(articulated.region);
                    joint_def.damping_ratio = articulated_config.damping_ratio.max(0.0);
                    let max_force = articulated_config.max_force.max(0.0)
                        * articulated_config.force_scale(articulated.region);
                    joint_def.lower_spring_force = -max_force;
                    joint_def.upper_spring_force = max_force;
                    // Keep the planned settings equal to the submitted recipe.
                    // On failure the owned target is dropped before publication.
                    if joint_def.normalize_lengths().is_err()
                        || ![joint_def.hertz, joint_def.damping_ratio, max_force]
                            .into_iter()
                            .all(f32::is_finite)
                    {
                        continue;
                    }
                    let mut claim = Box3dPickupConstraintClaim::planned(
                        input.actor,
                        body_entity,
                        serial,
                        runtime.world().id(),
                        target_id,
                        body,
                        box3d::JointId::from_bits(0),
                        &joint_def,
                    );
                    let Ok(joint) = runtime.world().try_create_distance_joint(joint_def) else {
                        continue;
                    };
                    claim.joint = joint.id();
                    constraints.records.insert(input.actor, claim);
                    // The private record owns both handles after publication.
                    std::mem::forget(joint);
                    std::mem::forget(target);
                }
                commands.entity(input.actor).insert(Box3dHolding {
                    body: body_entity,
                    local_point: body_rotation.inverse() * (hit_point - body_position),
                });
                state.held_body = Some(body_entity);
                if let Some(mut passage) = passage {
                    passage.hold = aim.map_or(Transform::IDENTITY, |(passage, _)| passage);
                }
            }
            Box3dPickupAction::Drop | Box3dPickupAction::Throw => {
                let Ok((actor, _transform, look, _controller, mut state, holding, passage)) =
                    actors.get_mut(input.actor)
                else {
                    continue;
                };
                let Some(holding) = holding else {
                    continue;
                };
                // Capture the endpoint before retiring its ownership record. ECS
                // Holding and mutable runtime lookup tables are not native identity.
                let throw_body = if let Some(claim) = constraints.records.get(&input.actor) {
                    let expected = claim.submitted;
                    if claim.actor != input.actor
                        || holding.body != claim.held_entity
                        || state.held_body != Some(claim.held_entity)
                        || runtime.world().id() != expected.world
                        || runtime.body(claim.held_entity) != Some(expected.body_b)
                        || runtime.body_entity(expected.body_b) != Some(claim.held_entity)
                        || !expected.body_b.is_valid()
                        || expected.body_b.in_world(runtime.world()).is_none()
                        || expected.body_b.body_type() != box3d::BodyType::Dynamic
                    {
                        continue;
                    }
                    expected.body_b
                } else {
                    // Ordinary force-held props keep their existing behavior.
                    if state.held_body != Some(holding.body)
                        || articulated_bodies.get(holding.body).is_ok()
                    {
                        continue;
                    }
                    let Some(body) = runtime.body(holding.body) else {
                        continue;
                    };
                    if !body.is_valid()
                        || body.in_world(runtime.world()).is_none()
                        || body.body_type() != box3d::BodyType::Dynamic
                    {
                        continue;
                    }
                    body
                };
                // A body held through a passage goes along the mapped look.
                let hold = passage
                    .as_deref()
                    .map_or(Transform::IDENTITY, |passage| passage.hold);
                let ray_direction = hold.rotation * box3d_pickup_forward(look);
                if constraints.retire(input.actor, &runtime).is_err() {
                    continue;
                }
                if input.action == Box3dPickupAction::Throw {
                    throw_body
                        .set_linear_velocity(to_box3d_vec3(ray_direction * actor.throw_speed));
                }
                commands.entity(input.actor).remove::<Box3dHolding>();
                debug.hit_point = None;
                debug.target_point = None;
                state.held_body = None;
                if let Some(mut passage) = passage {
                    passage.hold = Transform::IDENTITY;
                }
            }
        }
    }
}

fn update_box3d_pickup_holds(
    mut commands: Commands,
    runtime: NonSend<Box3dRuntime>,
    time: Res<Time>,
    mut constraints: ResMut<Box3dPickupConstraints>,
    articulated_bodies: Query<&Box3dArticulatedPickup>,
    actors: Query<(
        Entity,
        &Box3dPickupActor,
        &Transform,
        &CharacterLook,
        &Box3dCharacterController,
        &Box3dCharacterControllerState,
        &Box3dHolding,
        Option<&Box3dHoldPassage>,
    )>,
    mut debug: ResMut<Box3dPickupDebugState>,
) {
    // Ownership cleanup is independent of elapsed simulation time.
    let mut stale: Vec<_> = constraints
        .records
        .iter()
        .filter_map(|(actor, claim)| {
            let current = actors
                .get(*actor)
                .is_ok_and(|(_, _, _, _, _, state, holding, _)| {
                    !state.noclip
                        && holding.body == claim.held_entity
                        && state.held_body == Some(claim.held_entity)
                        && runtime.body(claim.held_entity) == Some(claim.submitted.body_b)
                        && claim.submitted.body_b.is_valid()
                        && claim.submitted.body_b.body_type() == box3d::BodyType::Dynamic
                        && runtime.body_entity(claim.submitted.body_b) == Some(claim.held_entity)
                        && articulated_bodies.get(claim.held_entity).is_ok()
                        && Box3dPickupConstraints::graph_current(claim, &runtime)
                });
            (!current).then_some((claim.serial, *actor))
        })
        .collect();
    stale.sort_unstable_by_key(|(serial, _)| *serial);
    let mut retired = HashSet::new();
    for (_, actor) in stale {
        if constraints.retire(actor, &runtime).is_ok() {
            retired.insert(actor);
            commands.queue(move |world: &mut World| clear_pickup_holding(world, actor));
        }
    }
    if actors.is_empty() {
        debug.hit_point = None;
        debug.target_point = None;
    }
    let delta = time.delta_secs();
    if !delta.is_finite() || delta <= 0.0 {
        return;
    }
    for (actor_entity, actor, transform, look, controller, state, holding, passage) in &actors {
        if state.noclip
            || retired.contains(&actor_entity)
            || constraints.blocked.contains(&actor_entity)
        {
            continue;
        }
        let Some(body) = runtime.body(holding.body) else {
            continue;
        };
        if !body.is_valid() || body.body_type() != box3d::BodyType::Dynamic {
            continue;
        }
        // Through a passage, the point along the mapped look, where the
        // body is.
        let hold = passage.map_or(Transform::IDENTITY, |passage| passage.hold);
        let target = hold.transform_point(
            box3d_pickup_eye_position(transform, controller, state)
                + box3d_pickup_forward(look) * actor.preferred_distance.max(0.0),
        );
        debug.target_point = Some(target);
        if let Some(claim) = constraints.records.get(&actor_entity) {
            claim.submitted.body_a.set_target_transform(
                box3d::Transform::new(to_box3d_vec3(target), box3d::Quat::IDENTITY),
                delta,
                true,
            );
        } else {
            // A missing articulated graph never authorizes force-hold fallback.
            if articulated_bodies.get(holding.body).is_ok() {
                continue;
            }
            let Some(body_transform) = body.transform() else {
                continue;
            };
            let body_position = from_box3d_vec3(body_transform.p);
            let body_rotation = from_box3d_quat(body_transform.q);
            let anchor = body_position + body_rotation * holding.local_point;
            let anchor_velocity = from_box3d_vec3(body.world_point_velocity(to_box3d_vec3(anchor)));
            let error = target - anchor;
            let hold_hz = actor.hold_hz.max(0.0);
            let inverse_mass = body.inverse_mass();
            if inverse_mass <= 0.0 || hold_hz <= 0.0 {
                continue;
            }
            let desired_acceleration = (error * (hold_hz * hold_hz)
                - anchor_velocity * (2.0 * hold_hz))
                .clamp_length_max(actor.max_hold_acceleration.max(0.0));
            if let Some(impulse) =
                box3d_point_impulse_for_velocity_change(body, anchor, desired_acceleration * delta)
            {
                body.apply_linear_impulse(to_box3d_vec3(impulse), to_box3d_vec3(anchor), true);
            }

            let angular_velocity = from_box3d_vec3(body.angular_velocity());
            let damping = 1.0 + actor.hold_angular_damping.max(0.0) * delta;
            body.set_angular_velocity(to_box3d_vec3(angular_velocity / damping));
        }
        let Some(body_transform) = body.transform() else {
            continue;
        };
        let body_position = from_box3d_vec3(body_transform.p);
        let body_rotation = from_box3d_quat(body_transform.q);
        let anchor = body_position + body_rotation * holding.local_point;
        debug.hit_point = Some(anchor);
    }
}

fn box3d_point_impulse_for_velocity_change(
    body: box3d::BodyId,
    point: Vec3,
    velocity_change: Vec3,
) -> Option<Vec3> {
    if !velocity_change.is_finite() {
        return None;
    }
    let inverse_mass = body.inverse_mass();
    if !inverse_mass.is_finite() || inverse_mass <= 0.0 {
        return None;
    }

    let lever = point - from_box3d_vec3(body.world_center_of_mass());
    let inverse_inertia = body.world_inverse_rotational_inertia();
    let inverse_inertia = Mat3::from_cols(
        from_box3d_vec3(inverse_inertia.cx),
        from_box3d_vec3(inverse_inertia.cy),
        from_box3d_vec3(inverse_inertia.cz),
    );
    let response = |impulse: Vec3| {
        impulse * inverse_mass + (inverse_inertia * lever.cross(impulse)).cross(lever)
    };
    let point_inverse_mass =
        Mat3::from_cols(response(Vec3::X), response(Vec3::Y), response(Vec3::Z));
    let determinant = point_inverse_mass.determinant();
    if !determinant.is_finite() || determinant.abs() <= 1e-8 {
        return None;
    }
    let impulse = point_inverse_mass.inverse() * velocity_change;
    impulse.is_finite().then_some(impulse)
}

#[cfg(test)]
fn find_box3d_pickup_body(
    runtime: &Box3dRuntime,
    actor: &Box3dPickupActor,
    origin: Vec3,
    direction: Vec3,
) -> Option<(Entity, box3d::Vec3)> {
    find_box3d_pickup_body_along(
        runtime,
        actor,
        origin,
        direction * actor.max_distance.max(0.0),
    )
}

/// The body a `Pull` takes along the ray from `origin` by `translation`.
fn find_box3d_pickup_body_along(
    runtime: &Box3dRuntime,
    actor: &Box3dPickupActor,
    origin: Vec3,
    translation: Vec3,
) -> Option<(Entity, box3d::Vec3)> {
    let mut hit_body = None;
    runtime.world.cast_ray(
        to_box3d_vec3(origin),
        to_box3d_vec3(translation),
        actor.prop_filter,
        |hit| {
            let Some(body_entity) = runtime.body_entity_for_shape(hit.shape.id()) else {
                return 1.0;
            };
            let Some(body) = runtime.body(body_entity) else {
                return 1.0;
            };
            if !body.is_valid() || body.body_type() != box3d::BodyType::Dynamic {
                return hit.fraction;
            }
            let inverse_mass = body.inverse_mass();
            if inverse_mass <= 0.0 {
                return hit.fraction;
            }
            let mass = inverse_mass.recip();
            if mass > actor.max_prop_mass {
                return hit.fraction;
            }
            hit_body = Some((body_entity, hit.point));
            hit.fraction
        },
    );
    hit_body
}

fn box3d_pickup_forward(look: &CharacterLook) -> Vec3 {
    look.to_quat() * Vec3::NEG_Z
}

fn box3d_pickup_eye_position(
    transform: &Transform,
    controller: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
) -> Vec3 {
    let view_height = if state.crouching {
        controller.crouch_view_height
    } else {
        controller.view_height
    };
    transform.translation + Vec3::Y * (-controller.height * 0.5 + view_height)
}

fn step_box3d(config: Res<AhoyBox3dConfig>, time: Res<Time>, runtime: NonSend<Box3dRuntime>) {
    let delta = time.delta_secs();
    if delta > 0.0 {
        runtime.world.step(delta, config.sub_steps);
    }
}

fn writeback_box3d_transforms(
    mut bodies: Query<(
        &mut Transform,
        Option<&mut AhoyBox3dVelocity>,
        &AhoyBox3dNativeBody,
    )>,
) {
    for (mut transform, velocity, native_body) in &mut bodies {
        let Some(native_transform) = native_body.id.transform() else {
            continue;
        };
        transform.translation = from_box3d_vec3(native_transform.p);
        transform.rotation = from_box3d_quat(native_transform.q);

        if let Some(mut velocity) = velocity {
            velocity.linear = from_box3d_vec3(native_body.id.linear_velocity());
            velocity.angular = from_box3d_vec3(native_body.id.angular_velocity());
        }
    }
}

fn run_box3d_kcc(
    runtime: NonSend<Box3dRuntime>,
    time: Res<Time>,
    waters: Query<(Entity, &Box3dWater), Without<Box3dCharacterController>>,
    ladders: Query<(Entity, &Box3dLadder), Without<Box3dCharacterController>>,
    mut spatial: ParamSet<(
        TransformHelper,
        Query<(
            &Box3dCharacterController,
            &mut Box3dCharacterControllerState,
            &mut AccumulatedInput,
            &CharacterLook,
            &mut WaterState,
            &mut CharacterControllerOutput,
            &mut Transform,
        )>,
    )>,
) {
    // Resolve from current local transforms, not the render-frame globals:
    // volume owners can move during a fixed tick or gameplay rollback.
    let water_frames = {
        let transforms = spatial.p0();
        waters
            .iter()
            .filter_map(|(entity, water)| {
                transforms
                    .compute_global_transform(entity)
                    .ok()
                    .map(|frame| (*water, frame))
            })
            .collect::<Vec<_>>()
    };
    let ladder_frames = {
        let transforms = spatial.p0();
        ladders
            .iter()
            .filter_map(|(entity, ladder)| {
                transforms
                    .compute_global_transform(entity)
                    .ok()
                    .map(|frame| (*ladder, frame))
            })
            .collect::<Vec<_>>()
    };
    let delta = time.delta_secs();
    let mut characters = spatial.p1();
    for (cfg, mut state, mut input, look, mut water, mut output, mut transform) in &mut characters {
        prepare_box3d_kcc_tick(&time, &mut state, &mut output);

        if state.noclip {
            move_box3d_noclip_character(
                cfg,
                &mut state,
                &mut input,
                look,
                &mut water,
                &mut transform,
                delta,
            );
            continue;
        }

        depenetrate_box3d_character(&runtime, cfg, &state, &mut transform);
        update_box3d_grounded(&runtime, cfg, &mut state, &transform, delta);

        let started_crouching =
            handle_box3d_crouching(&runtime, cfg, &mut state, &input, &transform);
        if started_crouching && state.grounded.is_some() {
            clamp_box3d_velocity_to_crouch_speed(cfg, &mut state);
        }
        update_box3d_water(cfg, &state, &transform, &water_frames, &mut water);
        let on_ladder = water.level <= WaterLevel::Feet
            && box3d_character_touches_ladder(cfg, &state, &transform, &ladder_frames);
        if water.level > WaterLevel::Feet {
            state.grounded = None;
        }
        if on_ladder {
            state.grounded = None;
            state.crane_height_left = None;
            state.mantle = None;
        }

        if water.level <= WaterLevel::Feet && !on_ladder && state.grounded.is_none() {
            state.velocity.y -= cfg.gravity * 0.5 * delta;
        }

        let wish_velocity = calculate_wish_velocity(cfg, &state, &input, look);
        let wish_velocity_3d = calculate_3d_wish_velocity(cfg, &state, &input, look);
        update_box3d_crane_state(
            &runtime,
            cfg,
            &mut state,
            &mut input,
            &transform,
            wish_velocity,
        );
        if state.crane_height_left.is_some() {
            state.mantle = None;
        } else {
            update_box3d_mantle_state(
                &runtime,
                cfg,
                &mut state,
                &mut input,
                &transform,
                wish_velocity,
            );
        }
        handle_box3d_ledge_jump(cfg, &mut state, &mut input, look);

        if state.crane_height_left.is_some() {
            handle_box3d_crane_movement(
                &runtime,
                cfg,
                &mut state,
                &mut output,
                &mut transform,
                wish_velocity,
                delta,
            );
        } else if state.mantle.is_some() {
            handle_box3d_jump(
                &runtime,
                cfg,
                &mut state,
                &mut input,
                &transform,
                wish_velocity,
                delta,
            );
            handle_box3d_mantle_movement(
                &runtime,
                cfg,
                &mut state,
                &input,
                look,
                &mut output,
                &mut transform,
                wish_velocity_3d,
                delta,
            );
        } else if on_ladder {
            prepare_box3d_ladder_velocity(
                &runtime,
                cfg,
                &mut state,
                &mut input,
                look,
                &transform,
                wish_velocity,
                delta,
            );
            validate_box3d_velocity(cfg, &mut state);
            box3d_ladder_move(
                &runtime,
                cfg,
                &mut state,
                &mut output,
                &mut transform,
                delta,
            );
        } else {
            handle_box3d_jump(
                &runtime,
                cfg,
                &mut state,
                &mut input,
                &transform,
                wish_velocity,
                delta,
            );
            apply_box3d_friction_for_state(&runtime, cfg, &mut state, &water, delta);
            validate_box3d_velocity(cfg, &mut state);
            move_box3d_character_for_state(
                &runtime,
                cfg,
                &mut state,
                &mut input,
                &mut output,
                &mut transform,
                &water,
                wish_velocity,
                look,
                delta,
            );
        }

        let was_grounded = state.grounded.is_some();
        update_box3d_grounded(&runtime, cfg, &mut state, &transform, delta);
        if water.level > WaterLevel::Feet {
            state.grounded = None;
        }
        if on_ladder {
            state.grounded = None;
        }
        if was_grounded {
            update_box3d_climbdown_state(
                &runtime,
                cfg,
                &mut state,
                &mut input,
                &mut transform,
                wish_velocity,
            );
        }

        finish_box3d_kcc_tick(cfg, &water, on_ladder && input.crouched, &mut state, delta);
        validate_box3d_velocity(cfg, &mut state);
    }
}

fn move_box3d_noclip_character(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    look: &CharacterLook,
    water: &mut WaterState,
    transform: &mut Transform,
    delta: f32,
) {
    let movement = input.last_movement.unwrap_or_default();
    let orientation = look.to_quat();
    let mut direction = orientation * Vec3::NEG_Z * movement.y + orientation * Vec3::X * movement.x;
    if input.jumped.take().is_some() {
        direction += Vec3::Y;
    }
    if input.crouched {
        direction -= Vec3::Y;
    }

    state.velocity = direction.normalize_or_zero() * cfg.speed;
    state.platform_velocity = Vec3::ZERO;
    state.platform_angular_velocity = Vec3::ZERO;
    state.grounded = None;
    state.crouching = false;
    state.crane_height_left = None;
    state.mantle = None;
    *water = WaterState::default();
    transform.translation += state.velocity * delta;
}

fn prepare_box3d_kcc_tick(
    time: &Time,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
) {
    output.mantle = None;
    output.touching_entities.clear();
    state.last_ground.tick(time.delta());
    state.last_tac.tick(time.delta());
    state.last_step_up.tick(time.delta());
    state.last_step_down.tick(time.delta());
    state.tac_velocity *= 0.99;
}

fn apply_box3d_friction_for_state(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    water: &WaterState,
    delta: f32,
) {
    if water.level > WaterLevel::Feet {
        apply_box3d_water_friction(cfg, state, delta);
    } else if state.grounded.is_some() {
        apply_box3d_friction(runtime, cfg, state, delta);
    } else {
        apply_box3d_air_friction(cfg, state, delta);
    }
}

#[allow(clippy::too_many_arguments)]
fn move_box3d_character_for_state(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    water: &WaterState,
    wish_velocity: Vec3,
    look: &CharacterLook,
    delta: f32,
) {
    if water.level > WaterLevel::Feet {
        prepare_box3d_water_velocity(cfg, state, input, look, delta);
        box3d_water_move(runtime, cfg, state, output, transform, delta);
    } else if state.grounded.is_some() {
        if state.crouching && wish_velocity.length_squared() > f32::EPSILON {
            set_box3d_horizontal_velocity(state, wish_velocity);
        } else {
            ground_accelerate(cfg, state, wish_velocity, delta);
        }
        state.velocity.y = state.velocity.y.min(0.0);
        box3d_ground_move(runtime, cfg, state, output, transform, delta);
    } else {
        air_accelerate(cfg, state, wish_velocity, delta);
        box3d_move_and_slide(
            runtime,
            cfg,
            state,
            output,
            transform,
            state.velocity * delta,
        );
    }
}

fn finish_box3d_kcc_tick(
    cfg: &Box3dCharacterController,
    water: &WaterState,
    zero_gravity: bool,
    state: &mut Box3dCharacterControllerState,
    delta: f32,
) {
    if state.grounded.is_some() {
        state.velocity.y = state.platform_velocity.y;
        state.last_ground.reset();
    } else if water.level <= WaterLevel::Feet && !zero_gravity {
        state.velocity.y -= cfg.gravity * 0.5 * delta;
    }
}

fn spin_box3d_character_look(
    mut characters: Query<(&Box3dCharacterControllerState, &mut CharacterLook)>,
    time: Res<Time>,
    runtime: NonSend<Box3dRuntime>,
) {
    for (state, mut look) in &mut characters {
        let Some(ground) = state.grounded else {
            continue;
        };
        // Loose physics props carry the rider's position, not their view direction.
        // Kinematic platforms retain their authored rotation inheritance.
        let dynamic_support = ground
            .entity
            .and_then(|entity| runtime.body_entity_for_shape_entity(entity))
            .and_then(|entity| runtime.body(entity))
            .is_some_and(|body| body.is_valid() && body.body_type() == box3d::BodyType::Dynamic);
        if dynamic_support {
            continue;
        }
        *look = CharacterLook::from_quat(
            Quat::from_rotation_y(state.platform_angular_velocity.y * time.delta_secs())
                * look.to_quat(),
        );
    }
}

fn apply_box3d_kcc_impulses(
    runtime: NonSend<Box3dRuntime>,
    characters: Query<(
        Entity,
        &Box3dCharacterController,
        &CharacterControllerOutput,
        Option<&Box3dCharacterControllerOrder>,
    )>,
) {
    let mut impulses = Vec::new();
    for (character_entity, cfg, output, order) in &characters {
        let mut pushed_bodies = HashSet::new();
        for touch in &output.touching_entities {
            let Some(body_entity) = runtime.body_entity_for_shape_entity(touch.entity) else {
                continue;
            };
            if !pushed_bodies.insert(body_entity) {
                continue;
            }
            let Some(body) = runtime.body(body_entity) else {
                continue;
            };
            if !body.is_valid() || body.body_type() != box3d::BodyType::Dynamic {
                continue;
            }

            let impulse = calculate_box3d_push_impulse(
                body,
                cfg.push_mass,
                touch.point,
                -*touch.normal,
                touch.character_velocity,
            );
            if impulse.length_squared() <= f32::EPSILON || !impulse.is_finite() {
                continue;
            }

            impulses.push((
                body_entity,
                order
                    .map(|order| order.0)
                    .unwrap_or(character_entity.to_bits()),
                touch.point,
                impulse,
            ));
        }
    }
    impulses.sort_by_key(|(body_entity, character_order, ..)| {
        (body_entity.to_bits(), *character_order)
    });
    for (body_entity, _, point, impulse) in impulses {
        let Some(body) = runtime.body(body_entity) else {
            continue;
        };
        if body.is_valid() {
            body.apply_linear_impulse(to_box3d_vec3(impulse), to_box3d_vec3(point), true);
        }
    }
}

/// Calculates a character-to-dynamic-body push impulse at a contact point.
///
/// This accounts for the target body's current point velocity, inverse mass,
/// and angular response around its center of mass.
pub fn calculate_box3d_push_impulse(
    body: box3d::BodyId,
    character_mass: f32,
    point: Vec3,
    direction: Vec3,
    character_velocity: Vec3,
) -> Vec3 {
    if character_mass <= 0.0 || !character_mass.is_finite() {
        return Vec3::ZERO;
    }
    let direction = direction.normalize_or_zero();
    let body_velocity = from_box3d_vec3(body.world_point_velocity(to_box3d_vec3(point)));
    let closing_speed = direction.dot(character_velocity - body_velocity).max(0.0);
    if closing_speed <= f32::EPSILON {
        return Vec3::ZERO;
    }

    let lever = point - from_box3d_vec3(body.world_center_of_mass());
    let angular_axis = lever.cross(direction);
    let inverse_inertia = body.world_inverse_rotational_inertia();
    let angular_response = from_box3d_vec3(inverse_inertia.cx) * angular_axis.x
        + from_box3d_vec3(inverse_inertia.cy) * angular_axis.y
        + from_box3d_vec3(inverse_inertia.cz) * angular_axis.z;
    let angular_inverse_mass = direction.dot(angular_response.cross(lever)).max(0.0);
    let inverse_effective_mass =
        character_mass.recip() + body.inverse_mass() + angular_inverse_mass;
    if inverse_effective_mass <= f32::EPSILON || !inverse_effective_mass.is_finite() {
        return Vec3::ZERO;
    }

    direction * (closing_speed / inverse_effective_mass)
}

fn box3d_ground_move(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    delta: f32,
) {
    state.velocity.y = 0.0;
    let relative_velocity = state.velocity;
    let relative_tac_velocity = state.tac_velocity;

    // Carry the rider in a separate pass from their self-driven movement.
    // Collision clipping operates on `state.velocity`; clipping the combined
    // rider + platform velocity and then subtracting the platform velocity can
    // manufacture a large opposite relative velocity when a fast platform is
    // blocked by geometry.
    let mut platform_movement = state.platform_velocity * delta;
    platform_movement.y = 0.0;
    if platform_movement.length_squared() > f32::EPSILON {
        state.velocity = state.platform_velocity;
        box3d_move_and_slide(runtime, cfg, state, output, transform, platform_movement);
        state.velocity = relative_velocity;
        state.tac_velocity = relative_tac_velocity;
    }

    let mut movement = state.velocity * delta;
    movement.y = 0.0;

    if movement.length_squared() <= f32::EPSILON {
        snap_box3d_to_ground(runtime, cfg, state, transform);
        return;
    }

    if cast_box3d_character(runtime, cfg, state, transform.translation, movement).is_none() {
        let original_position = transform.translation;
        transform.translation += movement;
        depenetrate_box3d_character(runtime, cfg, state, transform);
        let direction = movement.normalize_or_zero();
        let achieved_progress = (transform.translation - original_position).dot(direction);
        if achieved_progress + cfg.skin_width >= movement.length() {
            snap_box3d_to_ground(runtime, cfg, state, transform);
            return;
        }

        // A sharp stair edge can evade the capsule cast at near-tangent
        // angles, only to be discovered by overlap recovery after moving.
        // Retry from the original position through the explicit step path
        // instead of keeping the backwards depenetration shove.
        transform.translation = original_position;
    }

    box3d_step_move(runtime, cfg, state, output, transform, movement);
    snap_box3d_to_ground(runtime, cfg, state, transform);
}

fn update_box3d_crane_state(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    transform: &Transform,
    wish_velocity: Vec3,
) {
    if state.mantle.is_some() {
        return;
    }
    if state.crane_height_left.is_some() {
        state.mantle = None;
        return;
    }
    let Some(crane_time) = input.craned.clone() else {
        return;
    };
    if crane_time.elapsed() > cfg.crane_input_buffer {
        return;
    }

    let Some(crane_height) =
        available_box3d_crane_height(runtime, cfg, state, transform, wish_velocity)
    else {
        state.crane_height_left = None;
        return;
    };

    input.craned = None;
    input.jumped = None;
    input.mantled = None;
    input.tac = None;
    state.mantle = None;
    state.grounded = None;
    state.platform_velocity = Vec3::ZERO;
    state.platform_angular_velocity = Vec3::ZERO;
    state.crane_height_left = Some(crane_height);
}

fn available_box3d_crane_height(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    transform: &Transform,
    wish_velocity: Vec3,
) -> Option<f32> {
    let wish_dir = Dir3::new(wish_velocity)
        .or_else(|_| Dir3::new(Vec3::new(state.velocity.x, 0.0, state.velocity.z)))
        .ok()?;
    let wall_hit = cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        *wish_dir * cfg.min_crane_ledge_space,
    )?;
    let wall_normal = Vec3::new(wall_hit.normal.x, 0.0, wall_hit.normal.z).normalize_or_zero();
    if (-wall_normal).dot(*wish_dir) < cfg.min_crane_cos {
        return None;
    }

    let up_hit = cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        Vec3::Y * cfg.crane_height,
    );
    let up_dist = up_hit.map(|hit| hit.distance).unwrap_or(cfg.crane_height);
    let probe_origin =
        transform.translation + Vec3::Y * up_dist - wall_normal * cfg.min_crane_ledge_space;
    let down_hit = cast_box3d_character(runtime, cfg, state, probe_origin, Vec3::NEG_Y * up_dist)?;
    if down_hit.normal.y < cfg.min_walk_cos {
        return None;
    }
    let crane_height = up_dist - down_hit.distance;
    if crane_height <= cfg.step_size || crane_height > cfg.crane_height {
        return None;
    }

    let landing_position =
        probe_origin + Vec3::NEG_Y * down_hit.distance + Vec3::Y * cfg.skin_width;
    if box3d_character_intersects(runtime, cfg, landing_position, state.crouching) {
        return None;
    }
    Some(crane_height)
}

fn handle_box3d_crane_movement(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    wish_velocity: Vec3,
    delta: f32,
) {
    let Some(crane_height) = state.crane_height_left else {
        return;
    };
    state.velocity.y = 0.0;
    ground_accelerate(cfg, state, wish_velocity, delta);
    state.velocity.y = 0.0;
    state.velocity += state.platform_velocity;

    let Ok((vel_dir, speed)) = Dir3::new_and_length(state.velocity) else {
        state.crane_height_left = None;
        state.velocity -= state.platform_velocity;
        return;
    };
    let wish_dir = Dir3::new(wish_velocity).unwrap_or(vel_dir);
    state.velocity -= state.platform_velocity;

    let Some(wall_hit) = cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        *wish_dir * cfg.min_crane_ledge_space,
    ) else {
        state.crane_height_left = None;
        return;
    };
    let wall_normal = Vec3::new(wall_hit.normal.x, 0.0, wall_hit.normal.z).normalize_or_zero();
    if (-wall_normal).dot(*wish_dir) < cfg.min_crane_cos {
        state.crane_height_left = None;
        return;
    }

    let vertical = Vec3::Y * (cfg.crane_speed * delta).min(crane_height);
    let top_hit = cast_box3d_character(runtime, cfg, state, transform.translation, vertical);
    let travel_dist = top_hit.map(|hit| hit.distance).unwrap_or(vertical.y);
    transform.translation.y += travel_dist;

    let saved_velocity = state.velocity;
    state.velocity = state.platform_velocity;
    box3d_move_and_slide(
        runtime,
        cfg,
        state,
        output,
        transform,
        state.velocity * delta,
    );
    state.velocity = saved_velocity;

    state.crane_height_left = if top_hit.is_some() {
        Some(0.0)
    } else {
        Some((crane_height - travel_dist).max(0.0))
    };
    state.last_step_up.reset();

    if state.crane_height_left != Some(0.0) {
        if cast_box3d_character(
            runtime,
            cfg,
            state,
            transform.translation,
            *vel_dir * cfg.min_crane_ledge_space,
        )
        .is_none()
        {
            transform.translation += *vel_dir * speed * delta;
            depenetrate_box3d_character(runtime, cfg, state, transform);
            state.crane_height_left = None;
        }
        return;
    }

    if cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        *vel_dir * cfg.min_crane_ledge_space,
    )
    .is_some()
    {
        state.crane_height_left = None;
        return;
    }
    transform.translation += *vel_dir * speed * delta;
    depenetrate_box3d_character(runtime, cfg, state, transform);
    state.crane_height_left = None;
}

fn update_box3d_mantle_state(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    transform: &Transform,
    wish_velocity: Vec3,
) {
    if state.mantle.is_some() {
        return;
    }
    let Some(mantle_time) = input.mantled.as_ref() else {
        return;
    };
    if mantle_time.elapsed() > cfg.mantle_input_buffer {
        return;
    }
    let Ok(wish_dir) = Dir3::new(wish_velocity) else {
        return;
    };
    let Some(wall_hit) = cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        *wish_dir * cfg.max_ledge_grab_distance,
    ) else {
        return;
    };
    let Ok(wall_normal) = Dir3::new(wall_hit.normal) else {
        return;
    };
    if (-wall_normal).dot(*wish_dir) < cfg.min_mantle_cos {
        return;
    }
    let Some(wall_entity) = wall_hit.entity else {
        return;
    };

    let hand_radius = (cfg.min_ledge_grab_space.x.max(cfg.min_ledge_grab_space.z) * 0.5).max(0.01);
    let inward_distance = cfg.radius + cfg.skin_width + cfg.min_ledge_grab_space.z * 0.5;
    // `mantle_height` is the hand probe's reach above the controller origin,
    // matching Ahoy's Avian controller. Adding the body height here made the
    // Box3D port able to grab ledges more than a full extra character tall.
    let probe_start =
        transform.translation + Vec3::Y * cfg.mantle_height - *wall_normal * inward_distance;
    let probe_distance = cfg.mantle_height;
    let Some(ledge_hit) = cast_box3d_sphere(
        runtime,
        probe_start,
        Vec3::NEG_Y * probe_distance,
        hand_radius,
        cfg.skin_width,
    ) else {
        return;
    };
    if ledge_hit.normal.y < cfg.min_walk_cos {
        return;
    }

    let feet_y = transform.translation.y - cfg.height * 0.5;
    let ledge_height = ledge_hit.point.y - feet_y;
    let max_ledge_height = cfg.height * 0.5 + cfg.mantle_height;
    let min_ledge_height = (cfg.height - cfg.climb_pull_up_height).max(cfg.step_size);
    if ledge_height + cfg.skin_width < min_ledge_height
        || ledge_height > max_ledge_height + cfg.skin_width
    {
        return;
    }
    let target_position = Vec3::new(
        ledge_hit.point.x,
        ledge_hit.point.y + cfg.height * 0.5 + cfg.skin_width + cfg.climb_pull_up_height,
        ledge_hit.point.z,
    );
    if box3d_character_intersects(runtime, cfg, target_position, state.crouching) {
        return;
    }

    state.grounded = None;
    state.velocity = Vec3::ZERO;
    state.mantle = Some(Box3dMantleState {
        wall_normal,
        ledge_position: ledge_hit.point,
        wall_entity,
        target_position,
        speed: cfg.mantle_speed,
        automatic: false,
    });
    input.craned = None;
    input.mantled = None;
    input.jumped = None;
}

fn update_box3d_climbdown_state(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    transform: &mut Transform,
    wish_velocity: Vec3,
) {
    if state.grounded.is_some() || state.mantle.is_some() {
        return;
    }
    if input.last_movement.unwrap_or_default().y >= 0.0 {
        return;
    }
    let Some(climbdown_time) = input.climbdown.clone() else {
        return;
    };
    if climbdown_time.elapsed() > cfg.climbdown_input_buffer {
        return;
    }
    if cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        Vec3::NEG_Y * cfg.crane_height,
    )
    .is_some()
    {
        return;
    }

    let original_position = transform.translation;
    let saved_mantle_input = input.mantled.take();
    transform.translation += Vec3::NEG_Y * cfg.crane_height;
    input.mantled = Some(climbdown_time);
    update_box3d_mantle_state(runtime, cfg, state, input, transform, -wish_velocity);
    transform.translation = original_position;

    if state.mantle.is_some() {
        input.craned = None;
        input.mantled = None;
        input.jumped = None;
        input.climbdown = None;
        input.tac = None;
    } else {
        input.mantled = saved_mantle_input;
    }
}

fn handle_box3d_mantle_movement(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &AccumulatedInput,
    look: &CharacterLook,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    wish_velocity: Vec3,
    delta: f32,
) {
    let Some(mantle) = state.mantle else {
        return;
    };
    output.mantle = Some(MantleOutput {
        wall_normal: mantle.wall_normal,
        ledge_position: mantle.ledge_position,
        wall_entity: mantle.wall_entity,
    });
    state.velocity = Vec3::ZERO;

    let to_target = mantle.target_position - transform.translation;
    if to_target.length_squared() <= cfg.skin_width * cfg.skin_width {
        transform.translation = mantle.target_position;
        state.mantle = None;
        state.last_step_up.reset();
        return;
    }

    let climb_factor = if mantle.automatic {
        1.0
    } else {
        calculate_box3d_climb_factor(cfg, input, look, wish_velocity)
    };
    if !mantle.automatic && climb_factor.abs() <= f32::EPSILON {
        return;
    }

    let vertical_left = to_target.y.max(0.0);
    let desired = if vertical_left > cfg.skin_width {
        Vec3::Y * (mantle.speed * delta * climb_factor).clamp(-vertical_left, vertical_left)
    } else {
        to_target
    };
    let movement = desired.clamp_length_max(mantle.speed * delta);
    let travel = cast_box3d_character(runtime, cfg, state, transform.translation, movement)
        .map(|hit| movement.normalize_or_zero() * hit.distance)
        .unwrap_or(movement);
    transform.translation += travel;
    state.velocity = travel / delta;
    state.last_step_up.reset();

    if travel.length_squared() + f32::EPSILON < movement.length_squared() {
        state.mantle = None;
    }
}

fn calculate_box3d_climb_factor(
    cfg: &Box3dCharacterController,
    input: &AccumulatedInput,
    look: &CharacterLook,
    wish_velocity: Vec3,
) -> f32 {
    if wish_velocity.length_squared() < 0.01 {
        return 0.0;
    }
    let movement = input.last_movement.unwrap_or_default().y;
    let cos = (kcc::forward(look.to_quat()) * movement.abs()).y;
    let factor = ((cos + cfg.climb_reverse_sin) * cfg.climb_sensitivity).clamp(-1.0, 1.0);
    if movement < 0.0 { -factor } else { factor }
}

fn handle_box3d_ledge_jump(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    look: &CharacterLook,
) {
    let Some(mantle_time) = input.mantled.as_ref() else {
        return;
    };
    if state.mantle.is_none()
        || mantle_time.elapsed() < cfg.mantle_input_buffer
        || input.jumped.is_none()
    {
        return;
    }
    let movement = input.last_movement.unwrap_or_default();
    let direction = if movement.y >= 0.0 {
        let forward = kcc::forward(look.to_quat());
        let flat_forward = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
        (Vec3::Y * cfg.ledge_jump_factor + flat_forward).normalize_or_zero()
    } else {
        Vec3::NEG_Y
    };

    state.mantle = None;
    state.last_tac.reset();
    input.jumped = None;
    input.mantled = None;
    input.tac = None;
    state.velocity +=
        direction * cfg.ledge_jump_power * (2.0 * cfg.gravity * cfg.jump_height).sqrt();
}

fn handle_box3d_jump(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    transform: &Transform,
    wish_velocity: Vec3,
    delta: f32,
) {
    let mut inherited_platform_velocity = Vec3::ZERO;
    let mut inherits_platform_velocity = false;
    let jump_direction =
        if state.grounded.is_none() && state.last_ground.elapsed() > cfg.coyote_time {
            let Some(direction) =
                handle_box3d_tac(runtime, cfg, state, input, transform, wish_velocity, delta)
            else {
                return;
            };
            direction
        } else {
            let Some(jump_time) = input.jumped.clone() else {
                return;
            };
            if jump_time.elapsed() > cfg.jump_input_buffer {
                return;
            }
            state.grounded = None;
            state.last_ground.set_elapsed(cfg.coyote_time);
            inherited_platform_velocity = state.platform_velocity;
            inherits_platform_velocity = true;
            Vec3::Y
        };

    input.jumped = None;
    input.tac = None;
    state.last_tac.reset();
    state.velocity +=
        jump_direction * (2.0 * cfg.gravity * cfg.jump_height).sqrt() + inherited_platform_velocity;
    state.platform_velocity_inherited |= inherits_platform_velocity;
    state.platform_velocity = Vec3::ZERO;
    state.platform_angular_velocity = Vec3::ZERO;
    if let Some(crane_input) = input.craned.as_mut() {
        crane_input.tick((cfg.crane_input_buffer - cfg.jump_crane_chain_time).max(Duration::ZERO));
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_box3d_tac(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &AccumulatedInput,
    transform: &Transform,
    wish_velocity: Vec3,
    delta: f32,
) -> Option<Vec3> {
    let tac_time = input.tac.as_ref()?;
    if tac_time.elapsed() > cfg.tac_input_buffer
        || wish_velocity.length_squared() < 0.1
        || state.last_tac.elapsed() < cfg.tac_cooldown
    {
        return None;
    }

    let normal = cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        state.velocity * delta,
    )
    .or_else(|| {
        cast_box3d_character(
            runtime,
            cfg,
            state,
            transform.translation,
            wish_velocity * delta,
        )
    })?
    .normal;

    calculate_box3d_tac_direction(cfg, state, normal, wish_velocity)
}

fn calculate_box3d_tac_direction(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    normal: Vec3,
    wish_velocity: Vec3,
) -> Option<Vec3> {
    if normal.y < -0.01 {
        return None;
    }

    let wish_unit = wish_velocity.normalize();
    let wish_dot = wish_unit.dot(normal);
    if -wish_dot > cfg.max_tac_cos {
        return None;
    }

    let vel_dot = state.velocity.dot(normal).min(0.0);
    state.velocity -= vel_dot * normal;
    let groundedness = state.tac_velocity.max(vel_dot).min(1.0);
    state.tac_velocity = 0.0;
    let flat_normal = Vec3::new(normal.x, 0.0, normal.z);
    let tac_wish = wish_unit - (wish_dot.min(0.0) - 1.0) * flat_normal;
    let tac_direction = (Vec3::Y * cfg.tac_jump_factor + tac_wish).normalize_or_zero();
    Some(tac_direction * groundedness * cfg.tac_power)
}

fn calculate_wish_velocity(
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    input: &AccumulatedInput,
    look: &CharacterLook,
) -> Vec3 {
    let movement = input.last_movement.unwrap_or_default();
    let mut forward = kcc::forward(look.to_quat());
    forward.y = 0.0;
    forward = forward.normalize_or_zero();
    let mut right = kcc::right(look.to_quat());
    right.y = 0.0;
    right = right.normalize_or_zero();

    let wish_velocity = movement.y * forward + movement.x * right;
    let speed = if state.grounded.is_none() {
        cfg.air_speed
    } else if state.crouching {
        cfg.speed * cfg.crouch_speed_scale
    } else {
        cfg.speed
    };
    wish_velocity.normalize_or_zero() * speed
}

fn calculate_3d_wish_velocity(
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    input: &AccumulatedInput,
    look: &CharacterLook,
) -> Vec3 {
    let movement = input.last_movement.unwrap_or_default();
    let wish_velocity =
        movement.y * kcc::forward(look.to_quat()) + movement.x * kcc::right(look.to_quat());
    let speed = if state.crouching {
        cfg.speed * cfg.crouch_speed_scale
    } else {
        cfg.speed
    };
    wish_velocity.normalize_or_zero() * speed
}

fn prepare_box3d_water_velocity(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    look: &CharacterLook,
    delta: f32,
) {
    let mut wish_velocity = calculate_3d_wish_velocity(cfg, state, input, look);
    if input.swim_up {
        input.swim_up = false;
        wish_velocity += Vec3::Y * cfg.speed;
    }
    if input.crouched {
        wish_velocity -= Vec3::Y * cfg.speed;
    }
    wish_velocity = wish_velocity.clamp_length_max(cfg.speed);
    if wish_velocity == Vec3::ZERO {
        wish_velocity -= Vec3::Y * cfg.water_gravity;
    }
    wish_velocity *= cfg.water_slowdown;

    water_accelerate(cfg, state, wish_velocity, delta);
}

fn box3d_water_move(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    delta: f32,
) {
    state.velocity += state.platform_velocity;
    let movement = state.velocity * delta;
    box3d_move_and_slide(runtime, cfg, state, output, transform, movement);
    state.velocity -= state.platform_velocity;
}

fn prepare_box3d_ladder_velocity(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &mut AccumulatedInput,
    look: &CharacterLook,
    transform: &Transform,
    wish_velocity: Vec3,
    delta: f32,
) {
    let movement = input.last_movement.unwrap_or_default();
    let mut ladder_velocity = Vec3::ZERO;
    let mut horizontal = wish_velocity;
    horizontal.y = 0.0;

    if movement.y > f32::EPSILON {
        let forward = kcc::forward(look.to_quat());
        if forward.y < -cfg.climb_reverse_sin {
            ladder_velocity -= Vec3::Y * cfg.speed;
        } else if box3d_ladder_pushes_into_adjacent_collider(
            runtime, cfg, state, transform, horizontal,
        ) {
            ladder_velocity += Vec3::Y * cfg.speed;
            horizontal = Vec3::ZERO;
        }
    } else if movement.y < -f32::EPSILON {
        ladder_velocity -= Vec3::Y * cfg.speed;
    }

    if input.swim_up {
        input.swim_up = false;
        ladder_velocity += Vec3::Y * cfg.speed;
    }
    if horizontal.length_squared() > f32::EPSILON {
        ladder_velocity += horizontal.clamp_length_max(cfg.speed);
    }
    ladder_velocity = ladder_velocity.clamp_length_max(cfg.speed);

    state.velocity = state.velocity.lerp(
        ladder_velocity,
        (cfg.water_acceleration_hz * delta).clamp(0.0, 1.0),
    );
}

fn box3d_ladder_pushes_into_adjacent_collider(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    transform: &Transform,
    horizontal_wish_velocity: Vec3,
) -> bool {
    let direction = horizontal_wish_velocity.normalize_or_zero();
    if direction.length_squared() <= f32::EPSILON {
        return false;
    }

    let probe_distance = cfg.skin_width + cfg.radius * 0.25;
    cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        direction * probe_distance,
    )
    .is_some_and(|hit| hit.normal.y.abs() < cfg.min_walk_cos && direction.dot(-hit.normal) > 0.5)
}

fn box3d_ladder_move(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    delta: f32,
) {
    let movement = state.velocity * delta;
    box3d_move_and_slide(runtime, cfg, state, output, transform, movement);
}

fn water_accelerate(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    wish_velocity: Vec3,
    delta: f32,
) {
    let Ok((wish_dir, wish_speed)) = Dir3::new_and_length(wish_velocity) else {
        return;
    };
    let current_speed = state.velocity.dot(*wish_dir);
    let add_speed = wish_speed - current_speed;
    if add_speed <= 0.0 {
        return;
    }
    let accel_speed = (wish_speed * cfg.water_acceleration_hz * delta).min(add_speed);
    state.velocity += accel_speed * wish_dir;
}

fn ground_accelerate(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    wish_velocity: Vec3,
    delta: f32,
) {
    let Ok((wish_dir, wish_speed)) = Dir3::new_and_length(wish_velocity) else {
        return;
    };
    let current_speed = state.velocity.dot(*wish_dir);
    let add_speed = wish_speed - current_speed;
    if add_speed <= 0.0 {
        return;
    }
    let accel_speed = (wish_speed * cfg.acceleration_hz * delta).min(add_speed);
    state.velocity += accel_speed * wish_dir;
}

fn air_accelerate(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    wish_velocity: Vec3,
    delta: f32,
) {
    let Ok((wish_dir, wish_speed)) = Dir3::new_and_length(wish_velocity) else {
        return;
    };
    let wish_speed_cap = wish_speed.min(cfg.max_air_wish_speed);
    let current_speed = state.velocity.dot(*wish_dir);
    let add_speed = wish_speed_cap - current_speed;
    if add_speed <= 0.0 {
        return;
    }
    let accel_speed = (wish_speed * cfg.air_acceleration_hz * delta).min(add_speed);
    state.velocity += accel_speed * wish_dir;
}

fn apply_box3d_friction(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    delta: f32,
) {
    let speed = state.velocity.xz().length();
    if speed < 0.001 {
        return;
    }
    let control = speed.max(cfg.stop_speed);
    let surface_friction = state
        .grounded
        .and_then(|ground| ground.entity)
        .and_then(|entity| runtime.shape(entity))
        .filter(|shape| shape.is_valid())
        .map(|shape| shape.friction())
        .unwrap_or(1.0);
    let drop = control * cfg.friction_hz * surface_friction * delta;
    let new_speed = (speed - drop).max(0.0);
    if new_speed != speed {
        state.velocity.x *= new_speed / speed;
        state.velocity.z *= new_speed / speed;
    }
}

fn apply_box3d_air_friction(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    delta: f32,
) {
    if cfg.air_friction <= 0.0 {
        return;
    }
    let speed = state.velocity.length();
    if speed < 0.001 {
        return;
    }
    let control = speed.max(cfg.stop_speed);
    let new_speed = (speed - control * cfg.friction_hz * cfg.air_friction * delta).max(0.0);
    if new_speed != speed {
        state.velocity *= new_speed / speed;
    }
}

fn apply_box3d_water_friction(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    delta: f32,
) {
    let speed = state.velocity.length();
    if speed < 0.001 {
        return;
    }
    let control = speed.max(cfg.stop_speed);
    let new_speed = (speed - control * cfg.friction_hz * delta).max(0.0);
    if new_speed != speed {
        state.velocity *= new_speed / speed;
    }
}

fn box3d_move_and_slide(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    movement: Vec3,
) {
    let mut remaining = movement;
    let mut planes = Vec::with_capacity(cfg.max_slides);
    for _ in 0..cfg.max_slides {
        if remaining.length_squared() <= f32::EPSILON {
            break;
        }

        if add_box3d_overlap_planes(
            runtime,
            cfg,
            state,
            transform.translation,
            remaining,
            &mut planes,
        ) {
            let old_velocity = state.velocity;
            state.velocity = clip_box3d_kcc_vector(state.velocity, &planes);
            state.tac_velocity += (old_velocity - state.velocity).length();
            remaining = clip_box3d_kcc_vector(remaining, &planes);
            continue;
        }

        let Some(hit) = cast_box3d_character(runtime, cfg, state, transform.translation, remaining)
        else {
            transform.translation += remaining;
            break;
        };

        push_box3d_touch(output, &hit, transform.translation, state.velocity);
        let clip_normal = box3d_kcc_contact_normal(cfg, state, hit.point, hit.normal);
        if remaining.dot(clip_normal) >= -1.0e-4 {
            transform.translation += remaining;
            break;
        }

        let travel = hit.distance.max(0.0);
        let direction = remaining.normalize_or_zero();
        transform.translation += direction * travel;
        if travel > 1.0e-4 && hit.normal.y >= -0.01 {
            transform.translation += hit.normal * cfg.skin_width;
        }

        if !planes.iter().any(|plane: &box3d::CollisionPlane| {
            from_box3d_vec3(plane.plane().normal).dot(clip_normal) > 0.999
        }) {
            planes.push(box3d::CollisionPlane::rigid(box3d::Plane {
                normal: to_box3d_vec3(clip_normal),
                offset: 0.0,
            }));
        }
        let old_velocity = state.velocity;
        state.velocity = clip_box3d_kcc_vector(state.velocity, &planes);
        state.tac_velocity += (old_velocity - state.velocity).length();

        let traveled = direction * travel;
        remaining -= traveled;
        remaining = clip_box3d_kcc_vector(remaining, &planes);
    }
}

fn clip_box3d_kcc_vector(mut vector: Vec3, planes: &[box3d::CollisionPlane]) -> Vec3 {
    let original_y = vector.y;
    let hits_ceiling = original_y > 0.0
        && planes.iter().any(|plane| {
            let normal = from_box3d_vec3(plane.plane().normal).normalize_or_zero();
            normal.y < -0.01 && vector.dot(normal) < 0.0
        });
    if hits_ceiling {
        vector.y = 0.0;
    }
    for _ in 0..MAX_BOX3D_CLIP_PASSES {
        let before = vector;
        for plane in planes {
            let normal = from_box3d_vec3(plane.plane().normal).normalize_or_zero();
            let into = vector.dot(normal);
            if into < 0.0 {
                vector -= normal * into;
            }
        }
        if vector.distance_squared(before) <= 1.0e-10 {
            break;
        }
    }
    if original_y <= 0.0 && vector.y < original_y {
        vector.y = original_y;
    }
    if vector.length_squared() <= 1.0e-10 {
        vector = Vec3::ZERO;
    }
    vector
}

fn box3d_kcc_contact_normal(
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    contact_point: Vec3,
    normal: Vec3,
) -> Vec3 {
    if normal.y >= -0.01 {
        return normal;
    }
    let upper_sphere_center = from_box3d_vec3(box3d_character_points(cfg, state.crouching)[1]).y;
    let head_contact_limit = upper_sphere_center + cfg.radius * 0.5 - cfg.skin_width;
    if contact_point.y >= head_contact_limit {
        return normal;
    }
    Vec3::new(normal.x, 0.0, normal.z).normalize_or_zero()
}

fn add_box3d_overlap_planes(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    origin: Vec3,
    movement: Vec3,
    planes: &mut Vec<box3d::CollisionPlane>,
) -> bool {
    let points = box3d_character_points(cfg, state.crouching);
    let mut added = false;
    runtime.world.collide_mover(
        to_box3d_vec3(origin),
        points,
        cfg.radius,
        box3d::QueryFilter::default(),
        |shape, plane| {
            if box3d_state_holds_shape(runtime, state, shape.id()) {
                return true;
            }
            let normal = box3d_kcc_contact_normal(
                cfg,
                state,
                from_box3d_vec3(plane.point),
                from_box3d_vec3(plane.plane.normal).normalize_or_zero(),
            );
            if movement.dot(normal) < -1.0e-4
                && !planes
                    .iter()
                    .any(|existing| from_box3d_vec3(existing.plane().normal).dot(normal) > 0.999)
            {
                planes.push(box3d::CollisionPlane::rigid(box3d::Plane {
                    normal: to_box3d_vec3(normal),
                    offset: 0.0,
                }));
                added = true;
            }
            planes.len() < MAX_BOX3D_DEPENETRATION_PLANES
        },
    );
    added
}

fn box3d_step_move(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    output: &mut CharacterControllerOutput,
    transform: &mut Transform,
    movement: Vec3,
) {
    let original_position = transform.translation;
    let original_velocity = state.velocity;
    let original_tac_velocity = state.tac_velocity;
    let original_touching_entities = output.touching_entities.clone();

    box3d_move_and_slide(runtime, cfg, state, output, transform, movement);
    let down_touching_entities = output.touching_entities.clone();
    let down_position = transform.translation;
    let down_velocity = state.velocity;
    let down_tac_velocity = state.tac_velocity;

    transform.translation = original_position;
    state.velocity = original_velocity;
    state.tac_velocity = original_tac_velocity;
    output.touching_entities = original_touching_entities;

    // Lift one skin width beyond the maximum accepted stair height. Raising
    // by exactly `step_size` leaves the capsule tangent to a maximum-height
    // tread, so the subsequent horizontal cast can still clip against its
    // sharp edge and bleed speed.
    let step_clearance = cfg.step_size + cfg.skin_width;
    let up = Vec3::Y * step_clearance;
    let up_distance = cast_box3d_character(runtime, cfg, state, transform.translation, up)
        .map(|hit| hit.distance)
        .unwrap_or(step_clearance);
    transform.translation.y += up_distance;

    // Match Ahoy's original step algorithm: after raising the character,
    // verify that there is enough forward clearance to actually stand on the
    // candidate step. This is a clearance cast, not an offset for the later
    // landing probe.
    let ledge_clearance = movement.normalize_or_zero() * cfg.min_step_ledge_space;
    if cast_box3d_character(runtime, cfg, state, transform.translation, ledge_clearance).is_some() {
        transform.translation = down_position;
        state.velocity = down_velocity;
        state.tac_velocity = down_tac_velocity;
        output.touching_entities = down_touching_entities;
        return;
    }

    box3d_move_and_slide(runtime, cfg, state, output, transform, movement);

    let down = Vec3::NEG_Y * step_clearance;
    let down_hit = cast_box3d_character(runtime, cfg, state, transform.translation, down)
        .filter(|hit| hit.normal.y >= cfg.min_walk_cos)
        .or_else(|| cast_box3d_flat_foot_ground(runtime, cfg, state, transform, step_clearance));
    let Some(down_hit) = down_hit else {
        transform.translation = down_position;
        state.velocity = down_velocity;
        state.tac_velocity = down_tac_velocity;
        output.touching_entities = down_touching_entities;
        return;
    };

    transform.translation.y -= down_hit.distance;
    depenetrate_box3d_character(runtime, cfg, state, transform);
    let up_position = transform.translation;
    let stepped_height = up_position.y - original_position.y;
    let down_dist = down_position.xz().distance_squared(original_position.xz());
    let up_dist = up_position.xz().distance_squared(original_position.xz());

    if stepped_height > cfg.step_size + cfg.skin_width || down_dist > up_dist + 1.0e-8 {
        transform.translation = down_position;
        state.velocity = down_velocity;
        state.tac_velocity = down_tac_velocity;
        output.touching_entities = down_touching_entities;
    } else {
        state.velocity.y = down_velocity.y;
        state.last_step_up.reset();
    }
}

fn push_box3d_touch(
    output: &mut CharacterControllerOutput,
    hit: &Box3dCastHit,
    character_position: Vec3,
    character_velocity: Vec3,
) {
    let Some(entity) = hit.entity else {
        return;
    };
    let Ok(normal) = Dir3::new(hit.normal) else {
        return;
    };
    output.touching_entities.push(TouchingEntity {
        entity,
        distance: hit.distance,
        point: hit.point,
        normal,
        character_position,
        character_velocity,
        collision_distance: hit.collision_distance,
    });
}

fn snap_box3d_to_ground(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    transform: &mut Transform,
) {
    let up = Vec3::Y * cfg.ground_distance;
    let up_distance = cast_box3d_character(runtime, cfg, state, transform.translation, up)
        .map(|hit| hit.distance)
        .unwrap_or(cfg.ground_distance);

    let original_position = transform.translation;
    let start = transform.translation + Vec3::Y * up_distance;
    let down_distance = up_distance + cfg.step_size;

    let Some(hit) = cast_box3d_character(runtime, cfg, state, start, Vec3::NEG_Y * down_distance)
    else {
        return;
    };
    if hit.normal.y < cfg.min_walk_cos || hit.distance <= cfg.ground_distance {
        return;
    }

    transform.translation = start + Vec3::NEG_Y * hit.distance;
    if original_position.y - transform.translation.y > cfg.step_down_detection_distance {
        state.last_step_down.reset();
    }
    depenetrate_box3d_character(runtime, cfg, state, transform);
}

fn update_box3d_grounded(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    transform: &Transform,
    delta: f32,
) {
    let mut moving_up_rapidly = state.velocity.y > cfg.unground_speed;
    if moving_up_rapidly && state.grounded.is_some() {
        moving_up_rapidly = (state.velocity.y - state.platform_velocity.y) > cfg.unground_speed;
    }
    if moving_up_rapidly {
        state.grounded = None;
        return;
    }

    let cast_distance = if state.platform_velocity.y < 0.0 {
        cfg.ground_distance - state.platform_velocity.y * delta
    } else {
        cfg.ground_distance
    };
    let capsule_hit = cast_box3d_character(
        runtime,
        cfg,
        state,
        transform.translation,
        Vec3::NEG_Y * cast_distance,
    )
    .or_else(|| overlap_box3d_ground(runtime, cfg, state, transform.translation));
    let old_ground = state.grounded;
    let new_ground = capsule_hit
        .filter(|hit| hit.normal.y >= cfg.min_walk_cos)
        .or_else(|| cast_box3d_flat_foot_ground(runtime, cfg, state, transform, cast_distance));

    if let Some(platform_hit) = new_ground.or(old_ground) {
        update_box3d_platform_velocity(runtime, state, platform_hit, transform.translation, delta);
    }
    state.grounded = new_ground;
    convert_landing_velocity_to_platform_relative(
        state,
        old_ground.is_none() && new_ground.is_some(),
    );
    if old_ground.is_none() && new_ground.is_none() && state.last_ground.elapsed() > cfg.coyote_time
    {
        state.platform_velocity = Vec3::ZERO;
        state.platform_angular_velocity = Vec3::ZERO;
    }
}

/// Probe the character's circular footprint as a flat sole.
///
/// The movement hull remains a capsule so walls and corners stay smooth, but
/// a capsule's rounded bottom produces a diagonal, unwalkable normal when it
/// lands partly on a platform edge. A real character controller should remain
/// supported while any meaningful part of its sole overlaps the platform.
fn cast_box3d_flat_foot_ground(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    transform: &Transform,
    cast_distance: f32,
) -> Option<Box3dCastHit> {
    let probe_radius = (cfg.skin_width * 0.5).max(0.001);
    let footprint_radius = (cfg.radius - cfg.skin_width - probe_radius).max(0.0);
    let feet_y = transform.translation.y - cfg.height * 0.5;
    let start_y = feet_y + cfg.ground_distance + probe_radius;
    let movement = Vec3::NEG_Y * (cfg.ground_distance + cast_distance + probe_radius);
    let distance = movement.length();
    let points = [box3d::Vec3::ZERO];
    let proxy = box3d::ShapeProxy::new(&points, probe_radius).ok()?;
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    let offsets = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Z,
        Vec3::NEG_X,
        Vec3::NEG_Z,
        Vec3::new(diagonal, 0.0, diagonal),
        Vec3::new(-diagonal, 0.0, diagonal),
        Vec3::new(-diagonal, 0.0, -diagonal),
        Vec3::new(diagonal, 0.0, -diagonal),
    ];
    let mut closest = None;

    for offset in offsets {
        let origin = Vec3::new(
            transform.translation.x + offset.x * footprint_radius,
            start_y,
            transform.translation.z + offset.z * footprint_radius,
        );
        runtime.world.cast_shape(
            to_box3d_vec3(origin),
            proxy,
            to_box3d_vec3(movement),
            box3d::QueryFilter::default(),
            |hit| {
                if box3d_state_holds_shape(runtime, state, hit.shape.id()) {
                    return 1.0;
                }
                let normal = from_box3d_vec3(hit.normal).normalize_or_zero();
                if normal.y < cfg.min_walk_cos {
                    return 1.0;
                }
                let collision_distance = hit.fraction * distance;
                if closest.as_ref().is_none_or(|current: &Box3dCastHit| {
                    collision_distance < current.collision_distance
                }) {
                    closest = Some(Box3dCastHit {
                        entity: runtime.shape_entity(hit.shape.id()),
                        distance: (collision_distance - cfg.ground_distance).max(0.0),
                        point: from_box3d_vec3(hit.point),
                        normal,
                        collision_distance,
                    });
                }
                hit.fraction
            },
        );
    }
    closest
}

fn convert_landing_velocity_to_platform_relative(
    state: &mut Box3dCharacterControllerState,
    landed: bool,
) {
    if !landed || !state.platform_velocity_inherited {
        return;
    }
    state.velocity -= state.platform_velocity;
    state.platform_velocity_inherited = false;
}

fn overlap_box3d_ground(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    origin: Vec3,
) -> Option<Box3dCastHit> {
    let points = box3d_character_points(cfg, state.crouching);
    let mut ground = None;
    runtime.world.collide_mover(
        to_box3d_vec3(origin),
        points,
        cfg.radius,
        box3d::QueryFilter::default(),
        |shape, plane| {
            if box3d_state_holds_shape(runtime, state, shape.id()) {
                return true;
            }
            let normal = from_box3d_vec3(plane.plane.normal).normalize_or_zero();
            if normal.y >= cfg.min_walk_cos {
                ground = Some(Box3dCastHit {
                    entity: runtime.shape_entity(shape.id()),
                    distance: 0.0,
                    point: from_box3d_vec3(plane.point),
                    normal,
                    collision_distance: 0.0,
                });
                return false;
            }
            true
        },
    );
    ground
}

fn update_box3d_platform_velocity(
    runtime: &Box3dRuntime,
    state: &mut Box3dCharacterControllerState,
    ground: Box3dCastHit,
    rider_position: Vec3,
    delta: f32,
) {
    let Some(collider_entity) = ground.entity else {
        state.platform_velocity = Vec3::ZERO;
        state.platform_angular_velocity = Vec3::ZERO;
        return;
    };
    let Some(body_entity) = runtime.body_entity_for_shape_entity(collider_entity) else {
        state.platform_velocity = Vec3::ZERO;
        state.platform_angular_velocity = Vec3::ZERO;
        return;
    };
    let Some(body) = runtime.body(body_entity).filter(|body| body.is_valid()) else {
        state.platform_velocity = Vec3::ZERO;
        state.platform_angular_velocity = Vec3::ZERO;
        return;
    };

    let angular_velocity = from_box3d_vec3(body.angular_velocity());
    let rotation = body
        .transform()
        .map(|transform| from_box3d_quat(transform.q))
        .unwrap_or(Quat::IDENTITY);
    state.platform_velocity = rigid_point_velocity(
        rider_position,
        from_box3d_vec3(body.world_center_of_mass()),
        rotation,
        from_box3d_vec3(body.linear_velocity()),
        angular_velocity,
        delta,
    );
    state.platform_angular_velocity = angular_velocity;
}

fn rigid_point_velocity(
    point: Vec3,
    center_of_mass: Vec3,
    rotation: Quat,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
    delta: f32,
) -> Vec3 {
    if !delta.is_finite() || delta <= 0.0 {
        return Vec3::ZERO;
    }
    let local_point = rotation.inverse() * (point - center_of_mass);
    let next_rotation = (Quat::from_scaled_axis(angular_velocity * delta) * rotation).normalize();
    let next_point = center_of_mass + linear_velocity * delta + next_rotation * local_point;
    (next_point - point) / delta
}

fn update_box3d_water(
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    transform: &Transform,
    waters: &[(Box3dWater, GlobalTransform)],
    water_state: &mut WaterState,
) {
    water_state.level = WaterLevel::None;
    water_state.speed = f32::MAX;

    let feet = transform.translation + Vec3::NEG_Y * (cfg.height * 0.5 - cfg.ground_distance);
    let active_height = if state.crouching {
        cfg.crouch_height.max(cfg.radius * 2.0)
    } else {
        cfg.height
    };
    let waist = feet + Vec3::Y * active_height * 0.5;
    let view_height = if state.crouching {
        cfg.crouch_view_height
    } else {
        cfg.view_height
    };
    let eye = feet + Vec3::Y * view_height;

    for (water, water_transform) in waters {
        let level = if box3d_water_contains(water, water_transform, eye) {
            WaterLevel::Head
        } else if box3d_water_contains(water, water_transform, waist) {
            WaterLevel::Waist
        } else if box3d_water_contains(water, water_transform, feet) {
            WaterLevel::Feet
        } else {
            WaterLevel::None
        };
        if level != WaterLevel::None {
            water_state.level = water_state.level.max(level);
            water_state.speed = water_state.speed.min(water.speed);
        }
    }
}

fn box3d_water_contains(water: &Box3dWater, transform: &GlobalTransform, point: Vec3) -> bool {
    let local_point = transform.affine().inverse().transform_point3(point);
    local_point.abs().cmple(water.half_extents).all()
}

fn box3d_character_touches_ladder(
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    transform: &Transform,
    ladders: &[(Box3dLadder, GlobalTransform)],
) -> bool {
    let feet = transform.translation + Vec3::NEG_Y * (cfg.height * 0.5 - cfg.ground_distance);
    let active_height = if state.crouching {
        cfg.crouch_height.max(cfg.radius * 2.0)
    } else {
        cfg.height
    };
    let waist = feet + Vec3::Y * active_height * 0.5;
    let eye = feet
        + Vec3::Y
            * if state.crouching {
                cfg.crouch_view_height
            } else {
                cfg.view_height
            };

    ladders.iter().any(|(ladder, ladder_transform)| {
        box3d_ladder_contains(ladder, ladder_transform, cfg.radius, feet)
            || box3d_ladder_contains(ladder, ladder_transform, cfg.radius, waist)
            || box3d_ladder_contains(ladder, ladder_transform, cfg.radius, eye)
    })
}

fn box3d_ladder_contains(
    ladder: &Box3dLadder,
    transform: &GlobalTransform,
    character_radius: f32,
    point: Vec3,
) -> bool {
    let local_point = transform.affine().inverse().transform_point3(point);
    let half_extents = ladder.half_extents + Vec3::new(character_radius, 0.0, character_radius);
    local_point.abs().cmple(half_extents).all()
}

fn handle_box3d_crouching(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
    input: &AccumulatedInput,
    transform: &Transform,
) -> bool {
    let was_crouching = state.crouching;
    if input.crouched {
        state.crouching = true;
    } else if state.crouching
        && !box3d_standing_headroom_blocked(runtime, cfg, transform.translation)
    {
        state.crouching = false;
    }
    !was_crouching && state.crouching
}

fn clamp_box3d_velocity_to_crouch_speed(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
) {
    let horizontal = state.velocity.xz();
    let max_speed = (cfg.speed * cfg.crouch_speed_scale).max(0.0);
    let clamped = horizontal.clamp_length_max(max_speed);
    state.velocity.x = clamped.x;
    state.velocity.z = clamped.y;
}

fn set_box3d_horizontal_velocity(state: &mut Box3dCharacterControllerState, velocity: Vec3) {
    state.velocity.x = velocity.x;
    state.velocity.z = velocity.z;
}

fn box3d_standing_headroom_blocked(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    origin: Vec3,
) -> bool {
    let points = box3d_character_points(cfg, false);
    let mut blocked = false;
    runtime.world.collide_mover(
        to_box3d_vec3(origin),
        points,
        cfg.radius,
        box3d::QueryFilter::default(),
        |_, plane| {
            let normal = from_box3d_vec3(plane.plane.normal).normalize_or_zero();
            if normal.y < -f32::EPSILON {
                blocked = true;
                return false;
            }
            true
        },
    );
    if blocked {
        return true;
    }

    let feet = origin.y - cfg.height * 0.5;
    let probe_origin = Vec3::new(origin.x, feet + cfg.radius + cfg.skin_width, origin.z);
    let probe_distance = (origin.y + cfg.height * 0.5 - probe_origin.y).max(0.0);
    runtime
        .world
        .cast_ray_closest(
            to_box3d_vec3(probe_origin),
            box3d::Vec3::new(0.0, probe_distance, 0.0),
            box3d::QueryFilter::default(),
        )
        .is_some()
}

fn box3d_character_intersects(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    origin: Vec3,
    crouching: bool,
) -> bool {
    let points = box3d_character_points(cfg, crouching);
    let mut intersects = false;
    runtime.world.collide_mover(
        to_box3d_vec3(origin),
        points,
        cfg.radius,
        box3d::QueryFilter::default(),
        |_, plane| {
            let normal = from_box3d_vec3(plane.plane.normal).normalize_or_zero();
            if normal.y >= cfg.min_walk_cos {
                return true;
            }
            intersects = true;
            false
        },
    );
    intersects
}

fn depenetrate_box3d_character(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    transform: &mut Transform,
) {
    let points = box3d_character_points(cfg, state.crouching);
    let mut planes = Vec::new();
    runtime.world.collide_mover(
        to_box3d_vec3(transform.translation),
        points,
        cfg.radius,
        box3d::QueryFilter::default(),
        |shape, plane| {
            if box3d_state_holds_shape(runtime, state, shape.id()) {
                return true;
            }
            let normal = box3d_kcc_contact_normal(
                cfg,
                state,
                from_box3d_vec3(plane.point),
                from_box3d_vec3(plane.plane.normal).normalize_or_zero(),
            );
            planes.push(box3d::CollisionPlane::rigid(box3d::Plane {
                normal: to_box3d_vec3(normal),
                offset: plane.plane.offset,
            }));
            planes.len() < MAX_BOX3D_DEPENETRATION_PLANES
        },
    );
    if planes.is_empty() {
        return;
    }

    let offset = box3d::solve_planes(box3d::Vec3::ZERO, &mut planes);
    transform.translation += from_box3d_vec3(offset);
}

fn cast_box3d_character(
    runtime: &Box3dRuntime,
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    origin: Vec3,
    movement: Vec3,
) -> Option<Box3dCastHit> {
    let distance = movement.length();
    if distance <= f32::EPSILON {
        return None;
    }

    let points = box3d_character_points(cfg, state.crouching);
    let proxy = box3d::ShapeProxy::new(&points, cfg.radius).ok()?;
    let mut closest: Option<Box3dCastHit> = None;
    runtime.world.cast_shape(
        to_box3d_vec3(origin),
        proxy,
        to_box3d_vec3(movement),
        box3d::QueryFilter::default(),
        |hit| {
            if box3d_state_holds_shape(runtime, state, hit.shape.id()) {
                return 1.0;
            }
            let collision_distance = hit.fraction * distance;
            let normal = from_box3d_vec3(hit.normal).normalize_or_zero();
            if movement.dot(normal) >= -1.0e-4 {
                return closest
                    .map(|hit| hit.collision_distance / distance)
                    .unwrap_or(1.0);
            }
            let safe_distance = (collision_distance - cfg.skin_width).max(0.0);
            let shape = hit.shape.id();
            closest = Some(Box3dCastHit {
                entity: runtime.shape_entity(shape),
                distance: safe_distance,
                point: from_box3d_vec3(hit.point),
                normal,
                collision_distance,
            });
            hit.fraction
        },
    );
    if closest.is_none() && movement.y > 0.0 {
        let direction = movement / distance;
        let cast_movement = movement + direction * cfg.skin_width;
        let cast_distance = cast_movement.length();
        runtime.world.cast_shape(
            to_box3d_vec3(origin - direction * cfg.skin_width),
            proxy,
            to_box3d_vec3(cast_movement),
            box3d::QueryFilter::default(),
            |hit| {
                if box3d_state_holds_shape(runtime, state, hit.shape.id()) {
                    return 1.0;
                }
                let collision_distance = hit.fraction * cast_distance;
                let normal = from_box3d_vec3(hit.normal).normalize_or_zero();
                if movement.dot(normal) >= -1.0e-4 {
                    return closest
                        .map(|hit| hit.collision_distance / cast_distance)
                        .unwrap_or(1.0);
                }
                let safe_distance = (collision_distance - cfg.skin_width).max(0.0);
                let shape = hit.shape.id();
                closest = Some(Box3dCastHit {
                    entity: runtime.shape_entity(shape),
                    distance: safe_distance.min(distance),
                    point: from_box3d_vec3(hit.point),
                    normal,
                    collision_distance,
                });
                hit.fraction
            },
        );
    }
    closest
}

fn box3d_state_holds_shape(
    runtime: &Box3dRuntime,
    state: &Box3dCharacterControllerState,
    shape: box3d::ShapeId,
) -> bool {
    let Some(held_body) = state.held_body else {
        return false;
    };
    runtime.body_entity_for_shape(shape) == Some(held_body)
}

fn cast_box3d_sphere(
    runtime: &Box3dRuntime,
    origin: Vec3,
    movement: Vec3,
    radius: f32,
    skin_width: f32,
) -> Option<Box3dCastHit> {
    let distance = movement.length();
    if distance <= f32::EPSILON {
        return None;
    }
    let points = [box3d::Vec3::ZERO];
    let proxy = box3d::ShapeProxy::new(&points, radius).ok()?;
    let mut closest = None;
    runtime.world.cast_shape(
        to_box3d_vec3(origin),
        proxy,
        to_box3d_vec3(movement),
        box3d::QueryFilter::default(),
        |hit| {
            let collision_distance = hit.fraction * distance;
            let safe_distance = (collision_distance - skin_width).max(0.0);
            let shape = hit.shape.id();
            closest = Some(Box3dCastHit {
                entity: runtime.shape_entity(shape),
                distance: safe_distance,
                point: from_box3d_vec3(hit.point),
                normal: from_box3d_vec3(hit.normal).normalize_or_zero(),
                collision_distance,
            });
            hit.fraction
        },
    );
    closest
}

/// Returns the capsule segment points used by the Box3D character controller.
///
/// The points are local to the character origin and should be paired with
/// [`Box3dCharacterController::radius`] when constructing a [`box3d::ShapeProxy`].
pub fn box3d_character_points(cfg: &Box3dCharacterController, crouching: bool) -> [box3d::Vec3; 2] {
    let height = if crouching {
        cfg.crouch_height
    } else {
        cfg.height
    }
    .max(cfg.radius * 2.0);
    let center_offset = (height - cfg.height) * 0.5;
    let half_segment = (height * 0.5 - cfg.radius).max(0.0);
    [
        box3d::Vec3::new(0.0, center_offset - half_segment, 0.0),
        box3d::Vec3::new(0.0, center_offset + half_segment, 0.0),
    ]
}

/// Calculates the controller's intended horizontal push velocity from input.
///
/// This is useful for deterministic integrations that need to snapshot all
/// physics state before applying character-to-dynamic-body impulses.
pub fn calculate_box3d_push_velocity(
    cfg: &Box3dCharacterController,
    state: &Box3dCharacterControllerState,
    input: &AccumulatedInput,
    look: &CharacterLook,
) -> Vec3 {
    let movement = input.last_movement.unwrap_or_default();
    let look = look.to_quat();
    let mut forward = look * Vec3::NEG_Z;
    forward.y = 0.0;
    forward = forward.normalize_or_zero();
    let mut right = look * Vec3::X;
    right.y = 0.0;
    right = right.normalize_or_zero();

    let wish_direction = movement.y * forward + movement.x * right;
    let speed = if state.grounded.is_none() {
        cfg.air_speed
    } else if state.crouching {
        cfg.speed * cfg.crouch_speed_scale
    } else {
        cfg.speed
    };

    wish_direction.normalize_or_zero() * speed
}

/// Calculates a deterministic linear push impulse without reading live body
/// velocity from Box3D.
///
/// Use this when body velocity was snapshotted before resolving a deterministic
/// batch of character pushes. For richer single-player behavior, prefer
/// [`calculate_box3d_push_impulse`], which also accounts for angular response
/// at the contact point.
pub fn calculate_box3d_linear_push_impulse(
    body_inverse_mass: f32,
    character_mass: f32,
    body_linear_velocity: Vec3,
    direction: Vec3,
    character_velocity: Vec3,
) -> Vec3 {
    if character_mass <= 0.0 || !character_mass.is_finite() {
        return Vec3::ZERO;
    }

    let direction = direction.normalize_or_zero();
    let closing_speed = direction
        .dot(character_velocity - body_linear_velocity)
        .max(0.0);
    if closing_speed <= f32::EPSILON {
        return Vec3::ZERO;
    }

    if body_inverse_mass <= 0.0 || !body_inverse_mass.is_finite() {
        return Vec3::ZERO;
    }

    let inverse_effective_mass = character_mass.recip() + body_inverse_mass;
    if inverse_effective_mass <= f32::EPSILON || !inverse_effective_mass.is_finite() {
        return Vec3::ZERO;
    }

    direction * (closing_speed / inverse_effective_mass)
}

fn validate_box3d_velocity(
    cfg: &Box3dCharacterController,
    state: &mut Box3dCharacterControllerState,
) {
    for value in state.velocity.as_mut() {
        if !value.is_finite() {
            *value = 0.0;
        }
    }
    state.velocity = state.velocity.clamp_length_max(cfg.max_speed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_body_registration_requires_both_maps_and_complete_budget() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig::default());
        let entity = Entity::from_bits(7);
        let body = box3d::BodyId::from_bits(0);
        let over_budget = Err(BodyRegistrationScanError::CapacityExceeded);
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 0),
            Ok(false)
        );

        runtime.bodies.insert(entity, body);
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 0),
            over_budget
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 1),
            Ok(false)
        );
        runtime.bodies.clear();
        runtime.body_entities.insert(body.to_bits(), entity);
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 0),
            over_budget
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 1),
            Ok(false)
        );

        runtime.bodies.insert(entity, body);
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 1),
            over_budget
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 2),
            Ok(true)
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, usize::MAX),
            Ok(true)
        );
        let absent = Entity::from_bits(8);
        assert_eq!(
            runtime.has_unique_body_registration(absent, body, 1),
            over_budget
        );
        assert_eq!(
            runtime.has_unique_body_registration(absent, body, 2),
            Ok(false)
        );
    }

    #[test]
    fn unique_body_registration_rejects_private_touching_aliases() {
        let entity = Entity::from_bits(7);
        let other_entity = Entity::from_bits(8);
        let body = box3d::BodyId::from_bits(0);
        let other_body = box3d::BodyId::from_bits(u64::MAX);
        for alias in 0..4 {
            let mut runtime = Box3dRuntime::new(AhoyBox3dConfig::default());
            runtime.register_body_id(entity, body);
            match alias {
                0 => {
                    runtime.bodies.insert(other_entity, body);
                }
                1 => {
                    runtime.bodies.insert(entity, other_body);
                }
                2 => {
                    runtime.body_entities.insert(other_body.to_bits(), entity);
                }
                3 => {
                    runtime.body_entities.insert(body.to_bits(), other_entity);
                }
                _ => unreachable!(),
            }
            let rows = runtime.bodies.len() + runtime.body_entities.len();
            assert_eq!(
                runtime.has_unique_body_registration(entity, body, rows - 1),
                Err(BodyRegistrationScanError::CapacityExceeded)
            );
            assert_eq!(
                runtime.has_unique_body_registration(entity, body, rows),
                Ok(false)
            );
        }
    }

    #[test]
    fn unique_body_registration_rejects_public_displaced_forward_alias() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig::default());
        let entity = Entity::from_bits(7);
        let other_entity = Entity::from_bits(8);
        let body = box3d::BodyId::from_bits(u64::MAX);
        runtime.register_body_id(entity, body);
        runtime.register_body_id(other_entity, body);
        runtime.register_body_id(entity, body);
        assert_eq!(runtime.body(entity), Some(body));
        assert_eq!(runtime.body_entity(body), Some(entity));
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 3),
            Ok(false)
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 2),
            Err(BodyRegistrationScanError::CapacityExceeded)
        );
    }

    #[test]
    fn unique_body_registration_rejects_public_displaced_reverse_alias() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig::default());
        let entity = Entity::from_bits(7);
        let body = box3d::BodyId::from_bits(0);
        let other_body = box3d::BodyId::from_bits(u64::MAX);
        runtime.register_body_id(entity, body);
        runtime.register_body_id(entity, other_body);
        runtime.register_body_id(entity, body);
        assert_eq!(runtime.body(entity), Some(body));
        assert_eq!(runtime.body_entity(body), Some(entity));
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 3),
            Ok(false)
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 2),
            Err(BodyRegistrationScanError::CapacityExceeded)
        );
    }

    #[test]
    fn unique_body_registration_compares_full_ids_and_ignores_unrelated_stale_rows() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig::default());
        let entity = Entity::from_bits(7);
        let next_entity = Entity::from_bits(7 | (1_u64 << 32));
        let body = box3d::BodyId::from_bits(7);
        let next_body = box3d::BodyId::from_bits(7 | (1_u64 << 48));
        assert_ne!(entity, next_entity);
        assert_ne!(body, next_body);
        runtime.register_body_id(entity, body);
        runtime.register_body_id(next_entity, next_body);
        // Unrelated one-sided rows need not be globally consistent or live.
        runtime
            .bodies
            .insert(Entity::from_bits(8), box3d::BodyId::from_bits(0));
        runtime.body_entities.insert(u64::MAX, Entity::from_bits(9));
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 6),
            Ok(true)
        );
        assert_eq!(
            runtime.has_unique_body_registration(next_entity, next_body, 6),
            Ok(true)
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, body, 5),
            Err(BodyRegistrationScanError::CapacityExceeded)
        );
        assert_eq!(
            runtime.has_unique_body_registration(entity, next_body, 6),
            Ok(false)
        );
        assert_eq!(
            runtime.has_unique_body_registration(next_entity, body, 6),
            Ok(false)
        );
    }

    #[test]
    fn native_checkpoint_observes_deferred_shapes_before_physics_step() {
        #[derive(Component)]
        struct Probe;
        #[derive(Resource, Default)]
        struct Observed(bool);
        fn produce(mut commands: Commands) {
            commands.spawn((
                Probe,
                AhoyBox3dBody::DYNAMIC,
                AhoyBox3dCollider::cuboid(Vec3::splat(0.5)),
                Transform::default(),
            ));
        }
        fn observe(world: &mut World) {
            let entity = world
                .query_filtered::<Entity, With<Probe>>()
                .single(world)
                .expect("deferred producer was materialized");
            let body = world
                .get::<AhoyBox3dNativeBody>(entity)
                .expect("native body registration was flushed")
                .id;
            let shape = world
                .get::<AhoyBox3dShape>(entity)
                .expect("native shape registration was flushed")
                .id;
            let runtime = world.non_send_resource::<Box3dRuntime>();
            assert_eq!(runtime.bodies.get(&entity), Some(&body));
            assert_eq!(runtime.shapes.get(&entity), Some(&shape));
            assert_eq!(
                body.transform().unwrap().p.y,
                0.0,
                "step ran before checkpoint"
            );
            world.resource_mut::<Observed>().0 = true;
        }
        let mut app = bevy_app::App::new();
        let mut time = Time::<()>::default();
        time.advance_by(Duration::from_secs_f32(1.0 / 60.0));
        app.insert_resource(time)
            .init_resource::<Observed>()
            .add_plugins(AhoyBox3dPlugin::default())
            .add_systems(FixedUpdate, produce.before(AhoyBox3dSystems::PrepareNative))
            .add_systems(
                FixedUpdate,
                observe.in_set(AhoyBox3dSystems::NativeSynchronized),
            );
        app.world_mut().run_schedule(FixedUpdate);
        assert!(app.world().resource::<Observed>().0);
        let world = app.world_mut();
        let entity = world
            .query_filtered::<Entity, With<Probe>>()
            .single(world)
            .unwrap();
        let body = world.get::<AhoyBox3dNativeBody>(entity).unwrap().id;
        assert!(
            body.transform().unwrap().p.y < 0.0,
            "native step did not follow checkpoint"
        );
    }
    #[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
    struct PickupTestStep;

    fn pickup_test_app() -> (bevy_app::App, Entity, Entity) {
        let mut app = bevy_app::App::new();
        app.init_resource::<Box3dPickupConstraints>()
            .init_resource::<Box3dArticulatedPickupConfig>()
            .init_resource::<Box3dPickupDebugState>()
            .insert_resource(Time::<()>::default())
            .add_message::<Box3dPickupInput>()
            .add_systems(
                PickupTestStep,
                (
                    handle_box3d_pickup_input,
                    bevy_ecs::schedule::ApplyDeferred,
                    update_box3d_pickup_holds,
                    bevy_ecs::schedule::ApplyDeferred,
                )
                    .chain(),
            );
        let controller = Box3dCharacterController::default();
        let state = Box3dCharacterControllerState::default();
        let origin = box3d_pickup_eye_position(&Transform::default(), &controller, &state);
        let direction = box3d_pickup_forward(&CharacterLook::default());
        let actor = app
            .world_mut()
            .spawn((Box3dPickupActor::default(), controller, state))
            .id();
        let held = app
            .world_mut()
            .spawn(Box3dArticulatedPickup::default())
            .id();
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let body = runtime
            .world()
            .create_body(box3d::BodyDef::dynamic_at(to_box3d_vec3(
                origin + direction * 2.0,
            )));
        let shape = body.create_box(
            box3d::Vec3::new(0.25, 0.25, 0.25),
            box3d::ShapeDef::default(),
        );
        let body_id = body.id();
        let shape_id = shape.id();
        std::mem::forget(shape);
        std::mem::forget(body);
        runtime.register_body_id(held, body_id);
        runtime.register_shape_id(held, held, shape_id);
        app.world_mut().insert_non_send_resource(runtime);
        (app, actor, held)
    }

    fn pickup_input(app: &mut bevy_app::App, actor: Entity, action: Box3dPickupAction) {
        app.world_mut()
            .write_message(Box3dPickupInput { actor, action });
        app.world_mut().run_schedule(PickupTestStep);
    }

    fn pickup_claim(app: &bevy_app::App) -> Box3dPickupConstraintClaim {
        let claims = box3d_pickup_constraint_claims(app.world(), 1).unwrap();
        assert_eq!(claims.len(), 1);
        claims[0]
    }

    #[test]
    fn pickup_publishes_bounded_normalized_recipe_without_overwriting_owner() {
        let (mut app, actor, held) = pickup_test_app();
        app.edit_schedule(PickupTestStep, |schedule| {
            schedule.set_build_settings(bevy_ecs::schedule::ScheduleBuildSettings {
                auto_insert_apply_deferred: false,
                ..Default::default()
            });
        });
        // Two messages before command application must still produce one graph.
        app.world_mut().write_message(Box3dPickupInput {
            actor,
            action: Box3dPickupAction::Pull,
        });
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        let claim = pickup_claim(&app);
        assert_eq!(claim.actor(), actor);
        assert_eq!(claim.held_entity(), held);
        assert!(claim.serial() > 0);
        let actual = claim.joint().distance_snapshot().unwrap();
        assert!(pickup_recipe_matches(claim.submitted(), actual));
        assert!(actual.length > 0.0);
        assert_eq!(app.world().get::<Box3dHolding>(actor).unwrap().body, held);
        assert_eq!(
            box3d_pickup_constraint_claims(app.world(), 0).unwrap_err(),
            Box3dPickupConstraintError::Capacity
        );
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        assert_eq!(pickup_claim(&app).joint(), claim.joint());
        assert_eq!(pickup_claim(&app).serial(), claim.serial());
    }

    #[test]
    fn throw_rejects_holding_retargeted_to_unrelated_entity() {
        let (mut app, actor, _) = pickup_test_app();
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        let claim = pickup_claim(&app);
        let unrelated = app.world_mut().spawn_empty().id();
        let unrelated_body = {
            let runtime = app.world().non_send_resource::<Box3dRuntime>();
            let body = runtime
                .world()
                .create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::ZERO));
            let id = body.id();
            std::mem::forget(body);
            id
        };
        app.world_mut()
            .non_send_resource_mut::<Box3dRuntime>()
            .register_body_id(unrelated, unrelated_body);
        app.world_mut().get_mut::<Box3dHolding>(actor).unwrap().body = unrelated;
        app.world_mut()
            .get_mut::<Box3dCharacterControllerState>(actor)
            .unwrap()
            .held_body = Some(unrelated);
        let before = unrelated_body.linear_velocity();
        let original_before = claim.submitted().body_b.linear_velocity();
        pickup_input(&mut app, actor, Box3dPickupAction::Throw);
        assert_eq!(unrelated_body.linear_velocity(), before);
        assert_eq!(claim.submitted().body_b.linear_velocity(), original_before);
        assert!(!claim.submitted().body_a.is_valid());
        assert!(!claim.joint().is_valid());
    }

    #[test]
    fn throw_rejects_replaced_native_mapping_for_same_held_entity() {
        let (mut app, actor, held) = pickup_test_app();
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        let claim = pickup_claim(&app);
        let replacement = {
            let runtime = app.world().non_send_resource::<Box3dRuntime>();
            let body = runtime
                .world()
                .create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::ZERO));
            let id = body.id();
            std::mem::forget(body);
            id
        };
        app.world_mut()
            .non_send_resource_mut::<Box3dRuntime>()
            .register_body_id(held, replacement);
        let before = replacement.linear_velocity();
        let original_before = claim.submitted().body_b.linear_velocity();
        pickup_input(&mut app, actor, Box3dPickupAction::Throw);
        assert_eq!(replacement.linear_velocity(), before);
        assert_eq!(claim.submitted().body_b.linear_velocity(), original_before);
        assert!(!claim.submitted().body_a.is_valid());
        assert!(!claim.joint().is_valid());
    }

    #[test]
    fn pickup_drop_throw_release_and_clear_retire_exact_owned_graph() {
        for mode in 0..4 {
            let (mut app, actor, held) = pickup_test_app();
            pickup_input(&mut app, actor, Box3dPickupAction::Pull);
            let claim = pickup_claim(&app);
            let held_body = claim.submitted().body_b;
            match mode {
                0 => pickup_input(&mut app, actor, Box3dPickupAction::Drop),
                1 => pickup_input(&mut app, actor, Box3dPickupAction::Throw),
                2 => release_box3d_pickup_actor(app.world_mut(), actor).unwrap(),
                _ => clear_box3d_pickup_constraints(app.world_mut()).unwrap(),
            }
            assert!(!claim.submitted().body_a.is_valid());
            assert!(!claim.joint().is_valid());
            assert!(held_body.is_valid());
            assert_eq!(
                app.world().non_send_resource::<Box3dRuntime>().body(held),
                Some(held_body)
            );
            assert!(
                box3d_pickup_constraint_claims(app.world(), 0)
                    .unwrap()
                    .is_empty()
            );
            clear_box3d_pickup_constraints(app.world_mut()).unwrap();
        }
    }

    #[test]
    fn stale_pickup_ownership_retires_at_zero_delta() {
        for mode in 0..5 {
            let (mut app, actor, held) = pickup_test_app();
            pickup_input(&mut app, actor, Box3dPickupAction::Pull);
            let claim = pickup_claim(&app);
            match mode {
                0 => {
                    app.world_mut().despawn(actor);
                }
                1 => {
                    app.world_mut().entity_mut(actor).remove::<Box3dHolding>();
                }
                2 => {
                    claim.submitted().body_b.destroy();
                }
                3 => {
                    app.world_mut()
                        .entity_mut(held)
                        .remove::<Box3dArticulatedPickup>();
                }
                _ => {
                    let replacement = {
                        let runtime = app.world().non_send_resource::<Box3dRuntime>();
                        let body = runtime
                            .world()
                            .create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::ZERO));
                        let id = body.id();
                        std::mem::forget(body);
                        id
                    };
                    app.world_mut()
                        .non_send_resource_mut::<Box3dRuntime>()
                        .register_body_id(held, replacement);
                }
            }
            app.world_mut().run_schedule(PickupTestStep);
            assert!(!claim.submitted().body_a.is_valid());
            assert!(!claim.joint().is_valid());
            assert!(
                box3d_pickup_constraint_claims(app.world(), 0)
                    .unwrap()
                    .is_empty()
            );
            if mode != 0 {
                assert!(app.world().get::<Box3dHolding>(actor).is_none());
            }
        }
    }

    #[test]
    fn pickup_retirement_refuses_extra_native_edges_and_preserves_claim() {
        let (mut app, actor, _) = pickup_test_app();
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        let claim = pickup_claim(&app);
        let extra = {
            let runtime = app.world().non_send_resource::<Box3dRuntime>();
            let target = claim.submitted().body_a.in_world(runtime.world()).unwrap();
            let held = claim.submitted().body_b.in_world(runtime.world()).unwrap();
            let joint = runtime
                .world()
                .create_distance_joint(box3d::DistanceJointDef::new(&target, &held));
            let id = joint.id();
            std::mem::forget(joint);
            id
        };
        assert_eq!(
            release_box3d_pickup_actor(app.world_mut(), actor),
            Err(Box3dPickupConstraintError::RetirementBlocked)
        );
        assert!(
            claim.submitted().body_a.is_valid() && claim.joint().is_valid() && extra.is_valid()
        );
        assert!(app.world().get::<Box3dHolding>(actor).is_some());
        assert_eq!(
            box3d_pickup_constraint_claims(app.world(), 32).unwrap_err(),
            Box3dPickupConstraintError::RetirementBlocked
        );
        assert_eq!(
            app.world_mut()
                .resource_mut::<Box3dPickupConstraints>()
                .reserve_serial(),
            Err(Box3dPickupConstraintError::RetirementBlocked)
        );
        // Removing the held endpoint removes both joints; exact retirement can retry.
        claim.submitted().body_b.destroy();
        clear_box3d_pickup_constraints(app.world_mut()).unwrap();
        assert!(!claim.submitted().body_a.is_valid());
        assert!(!extra.is_valid());
    }

    #[test]
    fn pickup_serial_and_claim_capacity_fail_without_native_allocation() {
        let mut constraints = Box3dPickupConstraints::default();
        constraints.serial = u64::MAX;
        assert_eq!(
            constraints.reserve_serial(),
            Err(Box3dPickupConstraintError::SerialExhausted)
        );
        let (mut app, actor, _) = pickup_test_app();
        app.world_mut()
            .resource_mut::<Box3dPickupConstraints>()
            .serial = u64::MAX;
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        assert!(app.world().get::<Box3dHolding>(actor).is_none());
        assert!(
            box3d_pickup_constraint_claims(app.world(), 0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn pickup_failure_drops_unpublished_target_and_claim_keeps_submitted_recipe() {
        let (mut app, actor, _) = pickup_test_app();
        app.world_mut()
            .resource_mut::<Box3dArticulatedPickupConfig>()
            .spring_hz = f32::INFINITY;
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        assert!(
            box3d_pickup_constraint_claims(app.world(), 0)
                .unwrap()
                .is_empty()
        );
        assert!(app.world().get::<Box3dHolding>(actor).is_none());
        let counters = app
            .world()
            .non_send_resource::<Box3dRuntime>()
            .world()
            .counters();
        assert_eq!((counters.body_count, counters.joint_count), (1, 0));
        app.world_mut()
            .insert_resource(Box3dArticulatedPickupConfig::default());
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        let claim = pickup_claim(&app);
        app.world_mut()
            .resource_mut::<Box3dArticulatedPickupConfig>()
            .spring_hz = 100.0;
        assert_eq!(
            pickup_claim(&app).submitted().hertz,
            claim.submitted().hertz
        );
        clear_box3d_pickup_constraints(app.world_mut()).unwrap();
    }

    #[test]
    fn pickup_retirement_refuses_foreign_runtime_without_destroying_either_world() {
        let (mut app, actor, _) = pickup_test_app();
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        let claim = pickup_claim(&app);
        let other = Box3dRuntime::new(AhoyBox3dConfig::default());
        assert_ne!(other.world().id(), claim.submitted().world);
        let result = app
            .world_mut()
            .resource_mut::<Box3dPickupConstraints>()
            .retire(actor, &other);
        assert_eq!(result, Err(Box3dPickupConstraintError::RetirementBlocked));
        assert!(claim.submitted().body_a.is_valid() && claim.joint().is_valid());
        assert_eq!(other.world().counters().body_count, 0);
        clear_box3d_pickup_constraints(app.world_mut()).unwrap();
    }

    #[test]
    fn ground_motion_rotates_view_only_for_kinematic_platforms() {
        use bevy_ecs::system::RunSystemOnce;

        for body_type in [box3d::BodyType::Dynamic, box3d::BodyType::Kinematic] {
            let mut world = World::new();
            let support = world.spawn_empty().id();
            // Compound props can report a shape entity distinct from the body owner.
            let shape_entity = world.spawn_empty().id();
            let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
                gravity: Vec3::ZERO,
                sub_steps: 8,
            });
            let body = runtime.world.create_body(box3d::BodyDef {
                body_type,
                ..Default::default()
            });
            let shape =
                body.create_box(box3d::Vec3::new(5.0, 0.25, 5.0), box3d::ShapeDef::default());
            let body_id = body.id();
            let shape_id = shape.id();
            std::mem::forget(shape);
            std::mem::forget(body);
            runtime.register_body_id(support, body_id);
            runtime.register_shape_id(shape_entity, support, shape_id);
            body_id.set_linear_velocity(box3d::Vec3::new(1.0, 0.0, 0.0));
            body_id.set_angular_velocity(box3d::Vec3::new(0.0, 2.0, 0.0));

            let delta = 1.0 / 60.0;
            let cfg = Box3dCharacterController::default();
            let pose = Transform::from_xyz(2.0, 0.25 + cfg.height * 0.5, 0.0);
            let mut state = Box3dCharacterControllerState::default();
            update_box3d_grounded(&runtime, &cfg, &mut state, &pose, delta);
            assert_eq!(state.grounded.unwrap().entity, Some(shape_entity));
            assert!(state.platform_velocity.length() > 0.1);
            assert!((state.platform_angular_velocity.y - 2.0).abs() < 1e-5);
            let look = CharacterLook {
                yaw: 0.7,
                pitch: -0.3,
            };
            let actor = world.spawn((state, look.clone())).id();
            let mut time = Time::<()>::default();
            time.advance_by(Duration::from_secs_f32(delta));
            world.insert_resource(time);
            world.insert_non_send_resource(runtime);
            world.run_system_once(spin_box3d_character_look).unwrap();

            let actual = world.get::<CharacterLook>(actor).unwrap();
            let expected_yaw = if body_type == box3d::BodyType::Dynamic {
                look.yaw
            } else {
                look.yaw + 2.0 * delta
            };
            assert!(
                (actual.yaw - expected_yaw).abs() < 1e-5,
                "support {body_type:?}: unexpected view rotation {actual:?}"
            );
            assert!((actual.pitch - look.pitch).abs() < 1e-5);
        }
    }

    #[test]
    fn character_remains_grounded_through_rotating_platform_half_turn() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            sub_steps: 8,
        });
        let platform_entity = Entity::from_bits(100);
        let shape_entity = Entity::from_bits(101);
        let platform = runtime
            .world
            .create_body(box3d::BodyDef::kinematic_at(box3d::Vec3::ZERO));
        let platform_shape =
            platform.create_box(box3d::Vec3::new(5.0, 0.25, 5.0), box3d::ShapeDef::default());
        let platform_id = platform.id();
        let platform_shape_id = platform_shape.id();
        std::mem::forget(platform_shape);
        std::mem::forget(platform);
        runtime.register_body_id(platform_entity, platform_id);
        runtime.register_shape_id(shape_entity, platform_entity, platform_shape_id);

        let cfg = Box3dCharacterController::default();
        let delta = 1.0 / 60.0;
        let mut state = Box3dCharacterControllerState::default();
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(2.0, 0.25 + cfg.height * 0.5, 0.0);
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);
        assert!(state.grounded.is_some());

        let steps = 65;
        for step in 1..=steps {
            let degrees = 180.0 * step as f32 / steps as f32;
            platform_id.set_target_transform(
                box3d::Transform::new(
                    box3d::Vec3::ZERO,
                    to_box3d_quat(Quat::from_rotation_y(degrees.to_radians())),
                ),
                delta,
                true,
            );
            box3d_ground_move(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                delta,
            );
            runtime.world.step(delta, 8);
            update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);
            assert!(
                state.grounded.is_some(),
                "lost platform at {degrees} degrees: {transform:?}"
            );
        }

        assert!((transform.translation.x + 2.0).abs() < 0.1, "{transform:?}");
        assert!(transform.translation.z.abs() < 0.1, "{transform:?}");
    }

    #[test]
    fn walking_speed_is_not_multiplied_on_rotating_platform() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            sub_steps: 8,
        });
        let platform_entity = Entity::from_bits(100);
        let shape_entity = Entity::from_bits(101);
        let platform = runtime
            .world
            .create_body(box3d::BodyDef::kinematic_at(box3d::Vec3::ZERO));
        let platform_shape =
            platform.create_box(box3d::Vec3::new(5.0, 0.25, 5.0), box3d::ShapeDef::default());
        let platform_id = platform.id();
        let platform_shape_id = platform_shape.id();
        std::mem::forget(platform_shape);
        std::mem::forget(platform);
        runtime.register_body_id(platform_entity, platform_id);
        runtime.register_shape_id(shape_entity, platform_entity, platform_shape_id);

        let cfg = Box3dCharacterController::default();
        let delta = 1.0 / 60.0;
        let walking_speed = 1.0;
        let mut state = Box3dCharacterControllerState::default();
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(2.0, 0.25 + cfg.height * 0.5, -1.0);
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);
        assert!(state.grounded.is_some());

        let steps = 60;
        for step in 1..=steps {
            let rotation =
                Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 * step as f32 / steps as f32);
            platform_id.set_target_transform(
                box3d::Transform::new(box3d::Vec3::ZERO, to_box3d_quat(rotation)),
                delta,
                true,
            );
            state.velocity = rotation * Vec3::NEG_Z * walking_speed;
            box3d_ground_move(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                delta,
            );
            runtime.world.step(delta, 8);
            update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);
            assert!(state.grounded.is_some(), "lost platform at step {step}");
        }

        let platform_local =
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).inverse() * transform.translation;
        assert!((platform_local.x - 2.0).abs() < 0.08, "{platform_local:?}");
        assert!((platform_local.z + 2.0).abs() < 0.08, "{platform_local:?}");
    }

    #[test]
    fn blocked_platform_transport_does_not_launch_rider_opposite_platform() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            sub_steps: 8,
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.25, 0.0)));
        let floor_shape =
            floor.create_box(box3d::Vec3::new(8.0, 0.25, 8.0), box3d::ShapeDef::default());
        let wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.0, -1.5)));
        let wall_shape =
            wall.create_box(box3d::Vec3::new(8.0, 1.0, 0.25), box3d::ShapeDef::default());

        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::X,
            platform_velocity: Vec3::new(0.0, 0.0, -252.0),
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        box3d_ground_move(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            1.0 / 60.0,
        );

        assert!(
            state.velocity.abs_diff_eq(Vec3::X, 1.0e-5),
            "{:?}",
            state.velocity
        );
        assert!(state.tac_velocity < 1.0e-5, "{}", state.tac_velocity);
        assert!(transform.translation.z > -1.5, "{transform:?}");

        std::mem::forget(wall_shape);
        std::mem::forget(floor_shape);
    }

    #[test]
    fn airborne_controller_discards_platform_velocity_after_coyote_time() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            sub_steps: 8,
        });
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            platform_velocity: Vec3::new(0.0, -39.0, -125.0),
            platform_angular_velocity: Vec3::Y,
            ..Default::default()
        };
        state
            .last_ground
            .set_elapsed(cfg.coyote_time + Duration::from_millis(1));

        update_box3d_grounded(&runtime, &cfg, &mut state, &Transform::IDENTITY, 1.0 / 60.0);

        assert_eq!(state.platform_velocity, Vec3::ZERO);
        assert_eq!(state.platform_angular_velocity, Vec3::ZERO);
    }

    #[test]
    fn box3d_defaults_track_avian_controller_defaults() {
        let avian = CharacterController::default();
        let box3d = Box3dCharacterController::default();

        assert_eq!(box3d.crouch_height, avian.crouch_height);
        assert_eq!(box3d.view_height, avian.standing_view_height);
        assert_eq!(box3d.speed, avian.speed);
        assert_eq!(box3d.air_speed, avian.air_speed);
        assert_eq!(box3d.jump_height, avian.jump_height);
        assert_eq!(box3d.crane_height, avian.crane_height);
        assert_eq!(box3d.mantle_height, avian.mantle_height);
        assert_eq!(box3d.skin_width, avian.move_and_slide.skin_width);
        assert_eq!(box3d.max_slides, avian.move_and_slide.max_planes);
    }

    #[test]
    fn crouching_keeps_capsule_feet_fixed() {
        let cfg = Box3dCharacterController::default();
        let standing = box3d_character_points(&cfg, false);
        let crouching = box3d_character_points(&cfg, true);

        let standing_foot = standing[0].y - cfg.radius;
        let crouching_foot = crouching[0].y - cfg.radius;
        assert_eq!(standing_foot, crouching_foot);
        assert!(crouching[1].y < standing[1].y);
    }

    #[test]
    fn entering_crouch_immediately_clamps_horizontal_speed() {
        let cfg = Box3dCharacterController {
            speed: 6.0,
            crouch_speed_scale: 0.5,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::new(6.0, -2.0, 8.0),
            ..Default::default()
        };

        clamp_box3d_velocity_to_crouch_speed(&cfg, &mut state);

        assert!((state.velocity.xz().length() - 3.0).abs() < 0.0001);
        assert_eq!(state.velocity.y, -2.0);
        assert!(
            state
                .velocity
                .xz()
                .normalize()
                .abs_diff_eq(Vec2::new(0.6, 0.8), 0.0001)
        );
    }

    #[test]
    fn entering_crouch_does_not_accelerate_slow_movement() {
        let cfg = Box3dCharacterController {
            speed: 6.0,
            crouch_speed_scale: 0.5,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::new(1.0, 0.0, 0.0),
            ..Default::default()
        };

        clamp_box3d_velocity_to_crouch_speed(&cfg, &mut state);

        assert_eq!(state.velocity, Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn crouched_ground_movement_uses_requested_speed_directly() {
        let cfg = Box3dCharacterController {
            speed: 12.0,
            crouch_speed_scale: 0.75,
            ..Default::default()
        };
        let input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            crouched: true,
            ..Default::default()
        };
        let state = Box3dCharacterControllerState {
            crouching: true,
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let wish_velocity =
            calculate_wish_velocity(&cfg, &state, &input, &CharacterLook::default());
        let mut moved_state = Box3dCharacterControllerState {
            velocity: Vec3::new(2.0, -1.0, 0.0),
            ..state
        };

        set_box3d_horizontal_velocity(&mut moved_state, wish_velocity);

        assert!((moved_state.velocity.xz().length() - 9.0).abs() < 0.0001);
        assert_eq!(moved_state.velocity.y, -1.0);
    }

    #[test]
    fn crouch_height_cannot_make_capsule_shorter_than_its_diameter() {
        let cfg = Box3dCharacterController {
            crouch_height: 0.1,
            ..Default::default()
        };
        let crouching = box3d_character_points(&cfg, true);

        assert_eq!(crouching[0], crouching[1]);
        assert_eq!(crouching[0].y - cfg.radius, -cfg.height * 0.5);
    }

    #[test]
    fn crouched_character_moves_on_flat_ground() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());

        let cfg = Box3dCharacterController {
            speed: 5.0,
            ..Default::default()
        };
        let delta = 1.0 / 60.0;
        let wish_velocity = Vec3::NEG_Z * cfg.speed * cfg.crouch_speed_scale;
        let mut state = Box3dCharacterControllerState {
            crouching: true,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);
        assert!(state.grounded.is_some());

        for _ in 0..8 {
            apply_box3d_friction(&runtime, &cfg, &mut state, delta);
            ground_accelerate(&cfg, &mut state, wish_velocity, delta);
            box3d_ground_move(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                delta,
            );
            update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);
        }

        assert!(
            transform.translation.z < -0.01,
            "crouched character did not move: transform={:?}, velocity={:?}",
            transform.translation,
            state.velocity
        );
    }

    #[test]
    fn crouch_input_swims_downward() {
        let cfg = Box3dCharacterController {
            speed: 5.0,
            water_acceleration_hz: 100.0,
            water_slowdown: 1.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            crouched: true,
            ..Default::default()
        };

        prepare_box3d_water_velocity(
            &cfg,
            &mut state,
            &mut input,
            &CharacterLook::default(),
            1.0 / 60.0,
        );

        assert!(state.velocity.y < 0.0);
    }

    #[test]
    fn standing_overlap_ignores_floor_contact_but_detects_low_ceiling() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let origin = Vec3::Y * cfg.height * 0.5;

        assert!(!box3d_character_intersects(&runtime, &cfg, origin, false));

        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.75, 0.0)));
        let _ceiling_shape =
            ceiling.create_box(box3d::Vec3::new(2.0, 0.25, 2.0), box3d::ShapeDef::default());

        assert!(box3d_character_intersects(&runtime, &cfg, origin, false));
        assert!(!box3d_character_intersects(&runtime, &cfg, origin, true));
    }

    #[test]
    fn standing_probe_ignores_tiny_floor_overlap() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let origin = Vec3::Y * (cfg.height * 0.5 - cfg.skin_width);

        assert!(!box3d_character_intersects(&runtime, &cfg, origin, false));
    }

    #[test]
    fn crouch_release_stands_beside_wall() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.7, 0.9, 0.0)));
        let _wall_shape =
            wall.create_box(box3d::Vec3::new(0.1, 1.0, 2.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            crouching: true,
            ..Default::default()
        };
        let input = AccumulatedInput::default();
        let transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);

        assert!(!state.crouching);
    }

    #[test]
    fn crouch_release_stands_after_leaving_low_space() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(-1.0, 1.55, 0.0)));
        let _ceiling_shape =
            ceiling.create_box(box3d::Vec3::new(1.0, 0.1, 1.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            crouching: true,
            ..Default::default()
        };
        let input = AccumulatedInput::default();
        let mut transform = Transform::from_xyz(-1.0, cfg.height * 0.5, 0.0);

        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);
        assert!(state.crouching);

        transform.translation.x = 1.0;
        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);
        assert!(!state.crouching);
    }

    #[test]
    fn crouch_release_stays_crouched_below_dynamic_body() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::new(0.0, 1.55, 0.0)));
        let _ceiling_shape =
            ceiling.create_box(box3d::Vec3::new(1.0, 0.1, 1.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            crouching: true,
            ..Default::default()
        };
        let input = AccumulatedInput::default();
        let transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);

        assert!(state.crouching);
    }

    #[test]
    fn crouch_release_stays_crouched_below_32_unit_ceiling() {
        const UNITS_PER_METER: f32 = 39.37008;
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let clearance = 32.0 / UNITS_PER_METER;
        let ceiling_thickness = 2.0 / UNITS_PER_METER;
        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                0.0,
                clearance + ceiling_thickness * 0.5,
                0.0,
            )));
        let _ceiling_shape = ceiling.create_box(
            box3d::Vec3::new(1.0, ceiling_thickness * 0.5, 1.0),
            box3d::ShapeDef::default(),
        );
        let cfg = Box3dCharacterController {
            height: 72.0 / UNITS_PER_METER,
            crouch_height: 36.0 / UNITS_PER_METER,
            radius: 16.0 / UNITS_PER_METER,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState {
            crouching: true,
            ..Default::default()
        };
        let input = AccumulatedInput::default();
        let transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);

        assert!(state.crouching);
    }

    #[test]
    fn crouch_release_stands_after_leaving_sloped_low_space() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::ZERO));
        let _ceiling_shape = ceiling.id().create_transformed_box(
            box3d::Vec3::new(1.1, 0.08, 1.0),
            box3d::Transform {
                p: box3d::Vec3::new(-1.0, 1.58, 0.0),
                q: to_box3d_quat(Quat::from_rotation_z(18.0_f32.to_radians())),
            },
            box3d::ShapeDef::default(),
        );
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            crouching: true,
            ..Default::default()
        };
        let input = AccumulatedInput::default();
        let mut transform = Transform::from_xyz(-1.0, cfg.height * 0.5, 0.0);

        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);
        assert!(state.crouching);

        transform.translation.x = 1.0;
        handle_box3d_crouching(&runtime, &cfg, &mut state, &input, &transform);
        assert!(!state.crouching);
    }

    #[test]
    fn held_body_is_ignored_by_character_casts() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let body_entity = Entity::from_bits(42);
        let shape_entity = body_entity;
        let wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 0.9, -1.0)));
        let shape = wall.create_box(box3d::Vec3::new(1.0, 0.9, 0.1), box3d::ShapeDef::default());
        let body_id = wall.id();
        let shape_id = shape.id();
        runtime.bodies.insert(body_entity, body_id);
        runtime.shapes.insert(shape_entity, shape_id);
        runtime.shape_bodies.insert(shape_entity, body_entity);
        runtime
            .shape_entities
            .insert(shape_id.to_bits(), shape_entity);

        let cfg = Box3dCharacterController::default();
        let clear_state = Box3dCharacterControllerState::default();
        let held_state = Box3dCharacterControllerState {
            held_body: Some(body_entity),
            ..Default::default()
        };
        let origin = Vec3::Y * cfg.height * 0.5;

        assert!(
            cast_box3d_character(&runtime, &cfg, &clear_state, origin, Vec3::NEG_Z * 2.0).is_some()
        );
        assert!(
            cast_box3d_character(&runtime, &cfg, &held_state, origin, Vec3::NEG_Z * 2.0).is_none()
        );
    }

    /// An actor whose grab goes through a passage (a portal) grabs what
    /// the mapped ray meets, not what is straight ahead, holds it toward the
    /// mapped look and throws it along it.
    #[test]
    fn pickup_through_a_passage_holds_and_throws_along_the_mapped_look() {
        let (mut app, actor, _) = pickup_test_app();
        let controller = Box3dCharacterController::default();
        let state = Box3dCharacterControllerState::default();
        let eye = box3d_pickup_eye_position(&Transform::default(), &controller, &state);
        let forward = box3d_pickup_forward(&CharacterLook::default());
        // In 1 m ahead, out 10 m to the side, turned a quarter.
        let passage = Transform::from_xyz(10.0, 0.0, 0.0)
            .with_rotation(Quat::from_rotation_y(core::f32::consts::FRAC_PI_2));
        let skip = 1.0;
        let (origin, direction, reach) = box3d_pickup_ray(
            &Box3dPickupActor::default(),
            eye,
            forward,
            Some((passage, skip)),
        );
        assert!((origin - passage.transform_point(eye + forward * skip)).length() < 1e-5);
        assert!((reach - 2.0).abs() < 1e-5);
        // A loose box 1 m on past the far opening (its near face 0.75 m on).
        let far = app.world_mut().spawn_empty().id();
        {
            let mut runtime = app.world_mut().non_send_resource_mut::<Box3dRuntime>();
            let body = runtime
                .world()
                .create_body(box3d::BodyDef::dynamic_at(to_box3d_vec3(
                    origin + direction,
                )));
            let shape = body.create_box(
                box3d::Vec3::new(0.25, 0.25, 0.25),
                box3d::ShapeDef::default(),
            );
            let (body_id, shape_id) = (body.id(), shape.id());
            std::mem::forget(shape);
            std::mem::forget(body);
            runtime.register_body_id(far, body_id);
            runtime.register_shape_id(far, far, shape_id);
        }
        app.world_mut()
            .get_mut::<Box3dHoldPassage>(actor)
            .expect("required by the actor")
            .aim = Some((passage, skip));
        pickup_input(&mut app, actor, Box3dPickupAction::Pull);
        assert_eq!(
            app.world().get::<Box3dHolding>(actor).unwrap().body,
            far,
            "the box through the passage, not the one straight ahead"
        );
        assert_eq!(
            app.world().get::<Box3dHoldPassage>(actor).unwrap().hold,
            passage
        );
        let distance = app
            .world()
            .get::<Box3dPickupActor>(actor)
            .unwrap()
            .preferred_distance;
        assert!((distance - (skip + 0.75)).abs() < 1e-3, "{distance}");

        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_secs_f32(1.0 / 60.0));
        app.world_mut().run_schedule(PickupTestStep);
        let target = app
            .world()
            .resource::<Box3dPickupDebugState>()
            .target_point
            .unwrap();
        let expected = passage.transform_point(eye + forward * distance);
        assert!((target - expected).length() < 1e-4, "{target} {expected}");

        pickup_input(&mut app, actor, Box3dPickupAction::Throw);
        assert!(app.world().get::<Box3dHolding>(actor).is_none());
        assert_eq!(
            app.world().get::<Box3dHoldPassage>(actor).unwrap().hold,
            Transform::IDENTITY
        );
        let runtime = app.world().non_send_resource::<Box3dRuntime>();
        let velocity = from_box3d_vec3(runtime.body(far).unwrap().linear_velocity());
        let expected = direction * Box3dPickupActor::default().throw_speed;
        assert!(
            (velocity - expected).length() < 1e-3,
            "{velocity} {expected}"
        );
    }

    #[test]
    fn pickup_ray_stops_at_static_body() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let wall_entity = Entity::from_bits(41);
        let prop_entity = Entity::from_bits(42);
        let wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 0.0, -1.0)));
        let wall_shape =
            wall.create_box(box3d::Vec3::new(0.5, 0.5, 0.05), box3d::ShapeDef::default());
        let prop = runtime
            .world
            .create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::new(0.0, 0.0, -2.0)));
        let prop_shape = prop.create_box(
            box3d::Vec3::new(0.25, 0.25, 0.25),
            box3d::ShapeDef {
                density: 1.0,
                ..Default::default()
            },
        );
        runtime.bodies.insert(wall_entity, wall.id());
        runtime.shapes.insert(wall_entity, wall_shape.id());
        runtime.shape_bodies.insert(wall_entity, wall_entity);
        runtime
            .shape_entities
            .insert(wall_shape.id().to_bits(), wall_entity);
        runtime.bodies.insert(prop_entity, prop.id());
        runtime.shapes.insert(prop_entity, prop_shape.id());
        runtime.shape_bodies.insert(prop_entity, prop_entity);
        runtime
            .shape_entities
            .insert(prop_shape.id().to_bits(), prop_entity);

        let picked = find_box3d_pickup_body(
            &runtime,
            &Box3dPickupActor::default(),
            Vec3::ZERO,
            box3d_pickup_forward(&CharacterLook::default()),
        );

        assert_eq!(picked, None);
    }

    #[test]
    fn water_volume_respects_transform() {
        let water = Box3dWater::cuboid(Vec3::new(2.0, 1.0, 0.5));
        let transform = Transform::from_xyz(3.0, 2.0, -1.0)
            .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .with_scale(Vec3::new(1.0, 2.0, 1.0));

        assert!(box3d_water_contains(
            &water,
            &GlobalTransform::from(transform),
            transform.transform_point(Vec3::new(1.5, 0.75, 0.25))
        ));
        assert!(!box3d_water_contains(
            &water,
            &GlobalTransform::from(transform),
            transform.transform_point(Vec3::new(2.1, 0.0, 0.0))
        ));
    }

    #[test]
    fn ladder_volume_includes_character_radius() {
        let ladder = Box3dLadder::cuboid(Vec3::new(0.05, 1.0, 0.5));
        let transform = GlobalTransform::from(Transform::from_xyz(0.0, 1.0, 0.0));

        assert!(box3d_ladder_contains(
            &ladder,
            &transform,
            0.4,
            Vec3::new(0.4, 1.0, 0.0)
        ));
        assert!(!box3d_ladder_contains(
            &ladder,
            &transform,
            0.4,
            Vec3::new(0.5, 1.0, 0.0)
        ));
    }

    #[test]
    fn ladder_input_moves_vertically() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 0.5, -0.8)));
        let _wall_shape =
            wall.create_box(box3d::Vec3::new(2.0, 1.0, 0.1), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController {
            speed: 5.0,
            water_acceleration_hz: 100.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState::default();
        let look = CharacterLook::default();
        let transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            ..Default::default()
        };

        prepare_box3d_ladder_velocity(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &look,
            &transform,
            Vec3::NEG_Z * cfg.speed,
            1.0 / 60.0,
        );

        assert!(state.velocity.y > 0.0, "{:?}", state.velocity);

        input.last_movement = Some(Vec2::NEG_Y);
        prepare_box3d_ladder_velocity(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &look,
            &transform,
            Vec3::ZERO,
            1.0 / 60.0,
        );

        assert!(state.velocity.y < 0.0, "{:?}", state.velocity);
    }

    #[test]
    fn ladder_forward_without_adjacent_collider_does_not_climb() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let cfg = Box3dCharacterController {
            speed: 5.0,
            water_acceleration_hz: 100.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            ..Default::default()
        };

        prepare_box3d_ladder_velocity(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &CharacterLook::default(),
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            Vec3::NEG_Z * cfg.speed,
            1.0 / 60.0,
        );

        assert!(
            state.velocity.y.abs() <= f32::EPSILON,
            "{:?}",
            state.velocity
        );
    }

    #[test]
    fn ladder_look_down_forward_moves_down() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let cfg = Box3dCharacterController {
            speed: 5.0,
            water_acceleration_hz: 100.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            ..Default::default()
        };
        let look = CharacterLook {
            pitch: -60.0_f32.to_radians(),
            ..Default::default()
        };

        prepare_box3d_ladder_velocity(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &look,
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            Vec3::ZERO,
            1.0 / 60.0,
        );

        assert!(state.velocity.y < 0.0, "{:?}", state.velocity);
    }

    #[test]
    fn ladder_crouch_still_allows_ladder_movement() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 0.5, -0.8)));
        let _wall_shape =
            wall.create_box(box3d::Vec3::new(2.0, 1.0, 0.1), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController {
            speed: 5.0,
            water_acceleration_hz: 100.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            crouched: true,
            ..Default::default()
        };

        prepare_box3d_ladder_velocity(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &CharacterLook::default(),
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            Vec3::NEG_Z * cfg.speed,
            1.0 / 60.0,
        );

        assert!(state.velocity.y > 0.0, "{:?}", state.velocity);
    }

    #[test]
    fn ladder_crouch_finish_tick_does_not_apply_gravity() {
        let cfg = Box3dCharacterController {
            gravity: 12.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState::default();

        finish_box3d_kcc_tick(&cfg, &WaterState::default(), true, &mut state, 1.0 / 60.0);

        assert_eq!(state.velocity.y, 0.0);
    }

    #[test]
    fn tac_redirects_glancing_movement_away_from_wall() {
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            tac_velocity: 1.0,
            ..Default::default()
        };
        let direction = calculate_box3d_tac_direction(
            &cfg,
            &mut state,
            Vec3::NEG_X,
            Vec3::new(0.5, 0.0, 0.866),
        )
        .unwrap();

        assert!(direction.x < 0.0);
        assert!(direction.y > 0.0);
        assert!(direction.z > 0.0);
        assert!((direction.length() - cfg.tac_power).abs() < 0.0001);
        assert_eq!(state.tac_velocity, 0.0);
    }

    #[test]
    fn tac_rejects_head_on_wall_approach() {
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            tac_velocity: 1.0,
            ..Default::default()
        };

        assert!(calculate_box3d_tac_direction(&cfg, &mut state, Vec3::NEG_X, Vec3::X).is_none());
        assert_eq!(state.tac_velocity, 1.0);
    }

    #[test]
    fn airborne_wish_velocity_uses_air_speed() {
        let cfg = Box3dCharacterController::default();
        let state = Box3dCharacterControllerState::default();
        let input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            ..Default::default()
        };

        let wish_velocity =
            calculate_wish_velocity(&cfg, &state, &input, &CharacterLook::default());

        assert!((wish_velocity.length() - cfg.air_speed).abs() < 0.0001);
    }

    #[test]
    fn air_friction_damps_airborne_velocity() {
        let cfg = Box3dCharacterController {
            air_friction: 1.0,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::X * cfg.speed,
            ..Default::default()
        };

        apply_box3d_air_friction(&cfg, &mut state, 1.0 / 60.0);

        assert!(state.velocity.x < cfg.speed, "{:?}", state.velocity);
    }

    #[test]
    fn upward_speed_can_unground_character() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::Y * (cfg.unground_speed + 1.0),
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };

        update_box3d_grounded(
            &runtime,
            &cfg,
            &mut state,
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            1.0 / 60.0,
        );

        assert!(state.grounded.is_none());
    }

    #[test]
    fn climb_factor_uses_input_and_look_pitch() {
        let cfg = Box3dCharacterController::default();
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            ..Default::default()
        };
        let look = CharacterLook {
            pitch: 0.0,
            ..Default::default()
        };

        let forward = calculate_box3d_climb_factor(&cfg, &input, &look, Vec3::NEG_Z * cfg.speed);
        assert!(forward > 0.0, "{forward}");

        input.last_movement = Some(Vec2::NEG_Y);
        let backward = calculate_box3d_climb_factor(&cfg, &input, &look, Vec3::Z * cfg.speed);
        assert!(backward < 0.0, "{backward}");

        input.last_movement = Some(Vec2::Y);
        let looking_down = CharacterLook {
            pitch: -std::f32::consts::FRAC_PI_2,
            ..Default::default()
        };
        let stalled =
            calculate_box3d_climb_factor(&cfg, &input, &looking_down, Vec3::NEG_Z * cfg.speed);
        assert!(stalled < forward, "{stalled} >= {forward}");
    }

    #[test]
    fn mantle_probe_finds_clear_ledge() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let ledge = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 0.75, -1.0)));
        let ledge_shape = ledge.create_box(
            box3d::Vec3::new(2.0, 0.75, 0.25),
            box3d::ShapeDef::default(),
        );
        let ledge_entity = Entity::from_bits(42);
        runtime
            .shape_entities
            .insert(ledge_shape.id().to_bits(), ledge_entity);

        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            mantled: Some(Stopwatch::new()),
            ..Default::default()
        };
        update_box3d_mantle_state(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            Vec3::NEG_Z * cfg.speed,
        );

        let mantle = state.mantle.unwrap();
        assert_eq!(mantle.wall_entity, ledge_entity);
        assert!(mantle.target_position.y > cfg.height * 0.5);
        assert!(input.mantled.is_none());

        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            craned: Some(Stopwatch::new()),
            mantled: Some(Stopwatch::new()),
            jumped: Some(Stopwatch::new()),
            ..Default::default()
        };
        update_box3d_crane_state(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            Vec3::NEG_Z * cfg.speed,
        );

        assert!(state.mantle.is_none());
        assert!(state.crane_height_left.is_some());
        assert!(input.craned.is_none());
        assert!(input.mantled.is_none());
        assert!(input.jumped.is_none());
    }

    #[test]
    fn mantle_probe_rejects_ledge_above_configured_reach() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let cfg = Box3dCharacterController::default();
        let feet_y = 0.0;
        let unreachable_top = feet_y + cfg.height * 0.5 + cfg.mantle_height + 0.1;
        let ledge = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                0.0,
                unreachable_top * 0.5,
                -1.0,
            )));
        let _ledge_shape = ledge.create_box(
            box3d::Vec3::new(2.0, unreachable_top * 0.5, 0.25),
            box3d::ShapeDef::default(),
        );
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            mantled: Some(Stopwatch::new()),
            ..Default::default()
        };

        update_box3d_mantle_state(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &Transform::from_xyz(0.0, cfg.height * 0.5, 0.0),
            Vec3::NEG_Z * cfg.speed,
        );

        assert!(state.mantle.is_none());
    }

    #[test]
    fn climbdown_enters_mantle_from_empty_ledge() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let ledge = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 0.75, -1.0)));
        let ledge_shape = ledge.create_box(
            box3d::Vec3::new(2.0, 0.75, 0.25),
            box3d::ShapeDef::default(),
        );
        let ledge_entity = Entity::from_bits(42);
        runtime
            .shape_entities
            .insert(ledge_shape.id().to_bits(), ledge_entity);

        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState::default();
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::NEG_Y),
            climbdown: Some(Stopwatch::new()),
            ..Default::default()
        };
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5 + cfg.crane_height, 0.0);
        let original_position = transform.translation;

        update_box3d_climbdown_state(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &mut transform,
            Vec3::Z * cfg.speed,
        );

        let mantle = state.mantle.unwrap();
        assert_eq!(mantle.wall_entity, ledge_entity);
        assert_eq!(transform.translation, original_position);
        assert!(input.climbdown.is_none());
        assert!(input.jumped.is_none());
    }

    #[test]
    fn ledge_jump_releases_mantle() {
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            mantle: Some(Box3dMantleState {
                wall_normal: Dir3::Z,
                ledge_position: Vec3::ZERO,
                wall_entity: Entity::from_bits(42),
                target_position: Vec3::Y,
                speed: cfg.mantle_speed,
                automatic: false,
            }),
            ..Default::default()
        };
        let mut mantle_input = Stopwatch::new();
        mantle_input.set_elapsed(cfg.mantle_input_buffer);
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            jumped: Some(Stopwatch::new()),
            mantled: Some(mantle_input),
            ..Default::default()
        };

        handle_box3d_ledge_jump(&cfg, &mut state, &mut input, &CharacterLook::default());

        assert!(state.mantle.is_none());
        assert!(state.velocity.y > 0.0);
        assert!(state.velocity.z < 0.0);
        assert!(input.jumped.is_none());
        assert!(input.mantled.is_none());
    }

    #[test]
    fn held_jump_does_not_release_fresh_mantle() {
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            mantle: Some(Box3dMantleState {
                wall_normal: Dir3::Z,
                ledge_position: Vec3::ZERO,
                wall_entity: Entity::from_bits(42),
                target_position: Vec3::Y,
                speed: cfg.mantle_speed,
                automatic: false,
            }),
            ..Default::default()
        };
        let mut input = AccumulatedInput {
            last_movement: Some(Vec2::Y),
            jumped: Some(Stopwatch::new()),
            mantled: None,
            ..Default::default()
        };

        handle_box3d_ledge_jump(&cfg, &mut state, &mut input, &CharacterLook::default());

        assert!(state.mantle.is_some());
        assert_eq!(state.velocity, Vec3::ZERO);
        assert!(input.jumped.is_some());
    }

    #[test]
    fn grounded_jump_inherits_full_platform_velocity_once() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let cfg = Box3dCharacterController::default();
        let platform_velocity = Vec3::new(4.0, 1.5, -3.0);
        let initial_velocity = Vec3::new(0.5, 0.0, 0.25);
        let mut state = Box3dCharacterControllerState {
            velocity: initial_velocity,
            platform_velocity,
            platform_angular_velocity: Vec3::Y,
            grounded: Some(Box3dCastHit {
                entity: Some(Entity::from_bits(42)),
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut input = AccumulatedInput {
            jumped: Some(Stopwatch::new()),
            ..Default::default()
        };

        handle_box3d_jump(
            &runtime,
            &cfg,
            &mut state,
            &mut input,
            &Transform::default(),
            Vec3::ZERO,
            1.0 / 60.0,
        );

        let jump_impulse = Vec3::Y * (2.0 * cfg.gravity * cfg.jump_height).sqrt();
        assert!(
            state
                .velocity
                .abs_diff_eq(initial_velocity + platform_velocity + jump_impulse, 0.0001)
        );
        assert_eq!(state.platform_velocity, Vec3::ZERO);
        assert_eq!(state.platform_angular_velocity, Vec3::ZERO);
        assert!(state.platform_velocity_inherited);
        assert!(state.grounded.is_none());
        assert!(input.jumped.is_none());
    }

    #[test]
    fn landing_converts_inherited_world_velocity_back_to_platform_relative() {
        let platform_velocity = Vec3::new(4.0, 1.5, -3.0);
        let relative_velocity = Vec3::new(0.5, -8.0, 0.25);
        let mut state = Box3dCharacterControllerState {
            velocity: relative_velocity + platform_velocity,
            platform_velocity,
            platform_velocity_inherited: true,
            ..Default::default()
        };

        convert_landing_velocity_to_platform_relative(&mut state, true);

        assert!(state.velocity.abs_diff_eq(relative_velocity, 0.0001));
        assert!(!state.platform_velocity_inherited);
    }

    #[test]
    fn ordinary_ground_contact_does_not_remove_platform_velocity() {
        let velocity = Vec3::new(0.5, -8.0, 0.25);
        let mut state = Box3dCharacterControllerState {
            velocity,
            platform_velocity: Vec3::new(4.0, 1.5, -3.0),
            ..Default::default()
        };

        convert_landing_velocity_to_platform_relative(&mut state, true);

        assert_eq!(state.velocity, velocity);
    }

    #[test]
    fn movement_crosses_adjacent_floor_colliders() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let left = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(-2.5, -0.5, 0.0)));
        let _left_shape =
            left.create_box(box3d::Vec3::new(2.5, 0.5, 5.0), box3d::ShapeDef::default());
        let right = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                2.5, -0.4999, 0.0,
            )));
        let _right_shape =
            right.create_box(box3d::Vec3::new(2.5, 0.5, 5.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::X,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(-0.5, cfg.height * 0.5, 0.0);

        box3d_move_and_slide(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            Vec3::X,
        );

        assert!(transform.translation.x > 0.45, "{transform:?}");
        assert!(state.velocity.x > 0.99, "{:?}", state.velocity);
    }

    #[test]
    fn grounded_character_steps_up_16_unit_stair() {
        const UNITS_PER_METER: f32 = 39.37008;
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.05, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(3.0, 0.05, 3.0), box3d::ShapeDef::default());
        let stair_height = 16.0 / UNITS_PER_METER;
        let stair = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                0.0,
                stair_height * 0.5,
                -1.0,
            )));
        let _stair_shape = stair.create_box(
            box3d::Vec3::new(2.0, stair_height * 0.5, 0.5),
            box3d::ShapeDef::default(),
        );
        let cfg = Box3dCharacterController {
            height: 72.0 / UNITS_PER_METER,
            crouch_height: 36.0 / UNITS_PER_METER,
            radius: 16.0 / UNITS_PER_METER,
            ..Default::default()
        };
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::NEG_Z * 4.3,
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        for _ in 0..3 {
            box3d_ground_move(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                1.0 / 60.0,
            );
        }

        assert!(transform.translation.z < -0.1, "{transform:?}");
        assert!(
            transform.translation.y > cfg.height * 0.5 + stair_height * 0.8,
            "{transform:?}"
        );
        assert!(
            state.velocity.z <= -4.3 * 0.99,
            "step reduced forward speed: {:?}",
            state.velocity
        );
    }

    #[test]
    fn stair_above_step_height_does_not_teleport_character_upward() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.05, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(3.0, 0.05, 3.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let stair_height = cfg.step_size + 0.05;
        let stair = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                0.0,
                stair_height * 0.5,
                -1.0,
            )));
        let _stair_shape = stair.create_box(
            box3d::Vec3::new(2.0, stair_height * 0.5, 0.5),
            box3d::ShapeDef::default(),
        );
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::NEG_Z * cfg.speed,
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let starting_height = cfg.height * 0.5;
        let mut transform = Transform::from_xyz(0.0, starting_height, -0.35);

        box3d_ground_move(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            1.0 / 60.0,
        );

        assert!(
            (transform.translation.y - starting_height).abs() <= cfg.skin_width,
            "character was incorrectly raised: {transform:?}"
        );
    }

    #[test]
    fn near_maximum_stair_height_does_not_bleed_horizontal_speed() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.05, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(3.0, 0.05, 3.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let stair_height = cfg.step_size - cfg.skin_width * 0.5;
        let stair = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                0.0,
                stair_height * 0.5,
                -1.0,
            )));
        let _stair_shape = stair.create_box(
            box3d::Vec3::new(2.0, stair_height * 0.5, 0.5),
            box3d::ShapeDef::default(),
        );
        let approach_speed = 4.3;
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::NEG_Z * approach_speed,
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::ZERO,
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        for _ in 0..12 {
            box3d_ground_move(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                1.0 / 60.0,
            );
        }

        assert!(
            transform.translation.y > cfg.height * 0.5 + stair_height * 0.9,
            "failed to step onto near-maximum stair: {transform:?}"
        );
        assert!(
            state.velocity.z <= -approach_speed * 0.99,
            "step reduced forward speed: {:?}",
            state.velocity
        );
    }

    #[test]
    fn movement_slides_across_adjacent_wall_colliders() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let front = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(1.25, 1.0, 2.5)));
        let _front_shape =
            front.create_box(box3d::Vec3::new(0.5, 2.0, 2.5), box3d::ShapeDef::default());
        let back = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(1.25, 1.0, -2.5)));
        let _back_shape =
            back.create_box(box3d::Vec3::new(0.5, 2.0, 2.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::NEG_Z,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.05, cfg.height * 0.5, 0.5);

        box3d_move_and_slide(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            Vec3::NEG_Z,
        );

        assert!(transform.translation.z < -0.45, "{transform:?}");
        assert!(state.velocity.z < -0.99, "{:?}", state.velocity);
    }

    #[test]
    fn sustained_corner_push_does_not_jitter_position() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let left_wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(-1.25, 1.0, 0.0)));
        let _left_shape =
            left_wall.create_box(box3d::Vec3::new(0.5, 2.0, 2.0), box3d::ShapeDef::default());
        let front_wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.0, -1.25)));
        let _front_shape =
            front_wall.create_box(box3d::Vec3::new(2.0, 2.0, 0.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::new(-cfg.speed, 0.0, -cfg.speed).normalize() * cfg.speed,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);
        for tick in 0..8 {
            let previous = transform.translation;
            box3d_move_and_slide(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                Vec3::new(-1.0, 0.0, -1.0).normalize() * 0.2,
            );
            state.velocity = Vec3::new(-cfg.speed, 0.0, -cfg.speed).normalize() * cfg.speed;

            if tick > 5 {
                assert!(
                    (transform.translation - previous).length() <= 1.0e-4,
                    "corner push moved too far: previous={previous:?}, current={:?}",
                    transform.translation
                );
            }
        }
    }

    #[test]
    fn zero_distance_corner_hit_does_not_apply_skin_shove() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let left_wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(-1.25, 1.0, 0.0)));
        let _left_shape =
            left_wall.create_box(box3d::Vec3::new(0.5, 2.0, 2.0), box3d::ShapeDef::default());
        let front_wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.0, -1.25)));
        let _front_shape =
            front_wall.create_box(box3d::Vec3::new(2.0, 2.0, 0.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::new(-cfg.speed, 0.0, -cfg.speed).normalize() * cfg.speed,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(
            -0.05 - cfg.skin_width,
            cfg.height * 0.5,
            -0.05 - cfg.skin_width,
        );
        let original = transform.translation;

        box3d_move_and_slide(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            Vec3::new(-1.0, 0.0, -1.0).normalize() * 0.2,
        );

        assert!(
            (transform.translation - original).length() <= 1.0e-4,
            "zero-distance corner hit moved: original={original:?}, current={:?}",
            transform.translation
        );
        assert!(state.velocity.x.abs() <= 1.0e-4, "{:?}", state.velocity);
        assert!(state.velocity.z.abs() <= 1.0e-4, "{:?}", state.velocity);
    }

    #[test]
    fn grounded_corner_push_does_not_jitter_position() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let left_wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(-1.25, 1.0, 0.0)));
        let _left_shape =
            left_wall.create_box(box3d::Vec3::new(0.5, 2.0, 2.0), box3d::ShapeDef::default());
        let front_wall = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.0, -1.25)));
        let _front_shape =
            front_wall.create_box(box3d::Vec3::new(2.0, 2.0, 0.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let delta = 1.0 / 60.0;
        let wish_velocity = Vec3::new(-1.0, 0.0, -1.0).normalize() * cfg.speed;
        let mut state = Box3dCharacterControllerState::default();
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);

        for tick in 0..16 {
            let previous = transform.translation;
            apply_box3d_friction(&runtime, &cfg, &mut state, delta);
            ground_accelerate(&cfg, &mut state, wish_velocity, delta);
            box3d_ground_move(
                &runtime,
                &cfg,
                &mut state,
                &mut output,
                &mut transform,
                delta,
            );
            update_box3d_grounded(&runtime, &cfg, &mut state, &transform, delta);

            if tick > 2 {
                assert!(
                    (transform.translation - previous).length() <= 1.0e-4,
                    "corner push moved too far: previous={previous:?}, current={:?}, velocity={:?}",
                    transform.translation,
                    state.velocity
                );
            }
        }
    }

    #[test]
    fn ceiling_hit_does_not_push_character_through_floor() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.95, 0.0)));
        let _ceiling_shape =
            ceiling.create_box(box3d::Vec3::new(5.0, 0.05, 5.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::Y * 4.0,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        box3d_move_and_slide(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            Vec3::Y * 0.3,
        );
        depenetrate_box3d_character(&runtime, &cfg, &state, &mut transform);

        let feet_y = transform.translation.y - cfg.height * 0.5;
        assert!(feet_y >= -0.0001, "{transform:?}");
        assert!(state.velocity.y <= 0.0001, "{:?}", state.velocity);
    }

    #[test]
    fn ceiling_contact_clips_upward_velocity() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let ceiling = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, 1.85, 0.0)));
        let _ceiling_shape =
            ceiling.create_box(box3d::Vec3::new(5.0, 0.05, 5.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::Y * 4.0,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        box3d_move_and_slide(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            Vec3::Y * 0.2,
        );

        let feet_y = transform.translation.y - cfg.height * 0.5;
        assert!(feet_y >= -0.0001, "{transform:?}");
        assert!(state.velocity.y <= 0.0001, "{:?}", state.velocity);
    }

    #[test]
    fn angled_ceiling_does_not_redirect_jump_velocity_sideways() {
        let planes = [box3d::CollisionPlane::rigid(box3d::Plane {
            normal: box3d::Vec3::new(0.70710677, -0.70710677, 0.0),
            offset: 0.0,
        })];

        let clipped = clip_box3d_kcc_vector(Vec3::Y * 4.0, &planes);

        assert!(clipped.length_squared() <= 1.0e-8, "{clipped:?}");

        let moving = clip_box3d_kcc_vector(Vec3::new(1.0, 4.0, 0.0), &planes);
        assert!(moving.abs_diff_eq(Vec3::X, 0.0001), "{moving:?}");
    }

    #[test]
    fn low_sloped_contact_does_not_block_upward_jump_velocity() {
        const UNITS_PER_METER: f32 = 39.37008;
        let cfg = Box3dCharacterController {
            height: 57.6 / UNITS_PER_METER,
            crouch_height: 36.0 / UNITS_PER_METER,
            radius: 16.0 / UNITS_PER_METER,
            ..Default::default()
        };
        let state = Box3dCharacterControllerState::default();
        let character_center = cfg.height * 0.5;
        let clip_normal = box3d_kcc_contact_normal(
            &cfg,
            &state,
            Vec3::Y * (48.0 / UNITS_PER_METER - character_center),
            Vec3::new(0.70710677, -0.70710677, 0.0),
        );
        let planes = [box3d::CollisionPlane::rigid(box3d::Plane {
            normal: to_box3d_vec3(clip_normal),
            offset: 0.0,
        })];

        let clipped = clip_box3d_kcc_vector(Vec3::Y * 4.0, &planes);

        assert!(clipped.abs_diff_eq(Vec3::Y * 4.0, 0.0001), "{clipped:?}");

        let head_normal = box3d_kcc_contact_normal(
            &cfg,
            &state,
            Vec3::Y * (52.0 / UNITS_PER_METER - character_center),
            Vec3::new(0.70710677, -0.70710677, 0.0),
        );
        assert!(head_normal.y < -0.01, "{head_normal:?}");
    }

    #[test]
    fn downward_overhang_plane_does_not_add_downward_velocity() {
        let planes = [box3d::CollisionPlane::rigid(box3d::Plane {
            normal: box3d::Vec3::new(-0.70710677, -0.70710677, 0.0),
            offset: 0.0,
        })];

        let clipped = clip_box3d_kcc_vector(Vec3::X, &planes);

        assert!(clipped.x >= -0.0001, "{clipped:?}");
        assert!(clipped.y >= -0.0001, "{clipped:?}");
    }

    #[test]
    fn clipping_oblique_corner_does_not_reenter_previous_plane() {
        let planes = [
            box3d::CollisionPlane::rigid(box3d::Plane {
                normal: box3d::Vec3::new(1.0, 0.0, 0.0),
                offset: 0.0,
            }),
            box3d::CollisionPlane::rigid(box3d::Plane {
                normal: box3d::Vec3::new(-0.70710677, 0.0, 0.70710677),
                offset: 0.0,
            }),
        ];
        let clipped = clip_box3d_kcc_vector(Vec3::new(-1.0, 0.0, -1.0), &planes);

        for plane in planes {
            let normal = from_box3d_vec3(plane.plane().normal).normalize_or_zero();
            assert!(clipped.dot(normal) >= -1.0e-4, "{clipped:?}");
        }
    }

    #[test]
    fn head_height_platform_contact_does_not_inject_downward_motion() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape =
            floor.create_box(box3d::Vec3::new(5.0, 0.5, 5.0), box3d::ShapeDef::default());
        let platform = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(1.35, 0.82, 0.0)));
        let _platform_shape = platform.create_box(
            box3d::Vec3::new(0.25, 0.82, 2.0),
            box3d::ShapeDef::default(),
        );
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::X * 4.0,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.0, cfg.height * 0.5, 0.0);

        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);
        box3d_move_and_slide(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            Vec3::X * 0.8,
        );
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);

        let feet_y = transform.translation.y - cfg.height * 0.5;
        assert!(feet_y >= -0.0001, "{transform:?}");
        assert!(state.velocity.y >= -0.0001, "{:?}", state.velocity);
        assert!(state.grounded.is_some(), "{state:?}");
    }

    #[test]
    fn low_overhead_platform_keeps_character_on_moving_platform() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let moving = runtime
            .world
            .create_body(box3d::BodyDef::kinematic_at(box3d::Vec3::new(
                0.0, 1.5, -7.0,
            )));
        let _moving_shape =
            moving.create_box(box3d::Vec3::new(1.5, 0.15, 1.5), box3d::ShapeDef::default());
        let overhead = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                -2.0, 1.75, -7.0,
            )));
        let _overhead_shape =
            overhead.create_box(box3d::Vec3::new(2.0, 0.15, 1.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let platform_top = 1.65;
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::NEG_X * 12.0,
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::new(0.0, platform_top, -7.0),
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.8, platform_top + cfg.height * 0.5, -7.0);

        box3d_ground_move(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            1.0 / 60.0,
        );
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);

        let feet_y = transform.translation.y - cfg.height * 0.5;
        assert!(feet_y >= platform_top - 0.0001, "{transform:?}");
        assert!(state.grounded.is_some(), "{state:?}");
    }

    #[test]
    fn grounded_depenetration_does_not_push_character_below_moving_platform() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let moving = runtime
            .world
            .create_body(box3d::BodyDef::kinematic_at(box3d::Vec3::new(
                0.0, 1.5, -7.0,
            )));
        let _moving_shape =
            moving.create_box(box3d::Vec3::new(1.5, 0.15, 1.5), box3d::ShapeDef::default());
        let overhead = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                -2.0, 1.75, -7.0,
            )));
        let _overhead_shape =
            overhead.create_box(box3d::Vec3::new(2.0, 0.15, 1.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let platform_top = 1.65;
        let mut state = Box3dCharacterControllerState {
            grounded: Some(Box3dCastHit {
                entity: None,
                distance: 0.0,
                point: Vec3::new(0.0, platform_top, -7.0),
                normal: Vec3::Y,
                collision_distance: 0.0,
            }),
            ..Default::default()
        };
        let mut transform = Transform::from_xyz(0.65, platform_top + cfg.height * 0.5, -7.0);

        depenetrate_box3d_character(&runtime, &cfg, &state, &mut transform);
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);

        let feet_y = transform.translation.y - cfg.height * 0.5;
        assert!(feet_y >= platform_top - 0.0001, "{transform:?}");
        assert!(state.grounded.is_some(), "{state:?}");
    }

    #[test]
    fn grounded_probe_accepts_tiny_floor_overlap() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let moving = runtime
            .world
            .create_body(box3d::BodyDef::kinematic_at(box3d::Vec3::new(
                0.0, 1.5, -7.0,
            )));
        let _moving_shape =
            moving.create_box(box3d::Vec3::new(1.5, 0.15, 1.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let platform_top = 1.65;
        let mut state = Box3dCharacterControllerState::default();
        let transform = Transform::from_xyz(0.0, platform_top + cfg.height * 0.5 - 0.002, -7.0);

        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);

        assert!(state.grounded.is_some(), "{state:?}");
        let ground = state.grounded.unwrap();
        assert!(ground.normal.y >= cfg.min_walk_cos, "{ground:?}");
    }

    #[test]
    fn flat_foot_probe_supports_partial_platform_edge_landings() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let platform = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.1, 0.0)));
        let _platform_shape =
            platform.create_box(box3d::Vec3::new(0.5, 0.1, 2.0), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState::default();
        let transform = Transform::from_xyz(0.9, cfg.height * 0.5, 0.0);

        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);

        let ground = state
            .grounded
            .expect("flat foot should overlap the platform");
        assert!(ground.normal.y >= cfg.min_walk_cos, "{ground:?}");
    }

    #[test]
    fn low_head_platform_contact_keeps_floor_grounding() {
        let runtime = Box3dRuntime::new(AhoyBox3dConfig {
            gravity: Vec3::ZERO,
            ..Default::default()
        });
        let floor = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(0.0, -0.5, 0.0)));
        let _floor_shape = floor.create_box(
            box3d::Vec3::new(10.0, 0.5, 10.0),
            box3d::ShapeDef::default(),
        );
        let overhead = runtime
            .world
            .create_body(box3d::BodyDef::static_at(box3d::Vec3::new(
                -2.0, 1.75, -7.0,
            )));
        let _overhead_shape =
            overhead.create_box(box3d::Vec3::new(2.0, 0.15, 1.5), box3d::ShapeDef::default());
        let cfg = Box3dCharacterController::default();
        let mut state = Box3dCharacterControllerState {
            velocity: Vec3::NEG_X * 12.0,
            ..Default::default()
        };
        let mut output = CharacterControllerOutput::default();
        let mut transform = Transform::from_xyz(0.8, cfg.height * 0.5, -7.0);

        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);
        box3d_ground_move(
            &runtime,
            &cfg,
            &mut state,
            &mut output,
            &mut transform,
            1.0 / 60.0,
        );
        update_box3d_grounded(&runtime, &cfg, &mut state, &transform, 1.0 / 60.0);

        let feet_y = transform.translation.y - cfg.height * 0.5;
        assert!(feet_y >= -0.0001, "{transform:?}");
        assert!(state.grounded.is_some(), "{state:?}");
    }

    #[test]
    fn push_impulse_uses_reduced_effective_mass() {
        let world = box3d::World::new(box3d::Vec3::ZERO);
        let body = world.create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::ZERO));
        let _shape = body.create_box(
            box3d::Vec3::new(0.4, 0.4, 0.4),
            box3d::ShapeDef {
                density: 1.0,
                ..Default::default()
            },
        );
        let body_id = body.id();

        let impulse =
            calculate_box3d_push_impulse(body_id, 80.0, Vec3::ZERO, Vec3::X, Vec3::X * 12.0);
        assert!(impulse.x > 0.0 && impulse.x < 10.0, "{impulse:?}");

        body_id.apply_linear_impulse(to_box3d_vec3(impulse), box3d::Vec3::ZERO, true);
        let velocity = from_box3d_vec3(body_id.linear_velocity());
        assert!(velocity.x > 0.0 && velocity.x <= 12.0, "{velocity:?}");

        let separating =
            calculate_box3d_push_impulse(body_id, 80.0, Vec3::ZERO, Vec3::X, Vec3::NEG_X);
        assert_eq!(separating, Vec3::ZERO);
    }

    #[test]
    fn pickup_point_impulse_produces_requested_endpoint_velocity() {
        let world = box3d::World::new(box3d::Vec3::ZERO);
        let body = world.create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::ZERO));
        let _shape = body.create_box(
            box3d::Vec3::new(2.0, 0.2, 0.2),
            box3d::ShapeDef {
                density: 1.0,
                ..Default::default()
            },
        );
        let body_id = body.id();
        let point = Vec3::new(2.0, 0.0, 0.0);
        let requested = Vec3::new(0.2, -0.35, 0.1);
        let impulse = box3d_point_impulse_for_velocity_change(body_id, point, requested).unwrap();

        body_id.apply_linear_impulse(to_box3d_vec3(impulse), to_box3d_vec3(point), true);
        let actual = from_box3d_vec3(body_id.world_point_velocity(to_box3d_vec3(point)));

        assert!(
            actual.abs_diff_eq(requested, 1e-4),
            "{actual:?} vs {requested:?}"
        );
    }

    #[test]
    fn linear_push_impulse_uses_snapshotted_velocity() {
        let impulse =
            calculate_box3d_linear_push_impulse(0.5, 80.0, Vec3::ZERO, Vec3::X, Vec3::X * 12.0);
        assert!(impulse.x > 0.0 && impulse.x < 24.0, "{impulse:?}");

        let separating =
            calculate_box3d_linear_push_impulse(0.5, 80.0, Vec3::X * 12.0, Vec3::X, Vec3::ZERO);
        assert_eq!(separating, Vec3::ZERO);
    }

    #[test]
    fn external_compound_shapes_map_to_body_entity() {
        let mut runtime = Box3dRuntime::new(AhoyBox3dConfig::default());
        let body_entity = Entity::from_bits(7);
        let body = runtime
            .world()
            .create_body(box3d::BodyDef::dynamic_at(box3d::Vec3::ZERO));
        let body_id = body.id();
        let first = body
            .create_box(box3d::Vec3::new(0.5, 0.5, 0.5), box3d::ShapeDef::default())
            .id();
        let second = body
            .create_box(
                box3d::Vec3::new(0.25, 0.25, 0.25),
                box3d::ShapeDef::default(),
            )
            .id();
        std::mem::forget(body);

        runtime.register_body_id(body_entity, body_id);
        runtime.register_shape_id(body_entity, body_entity, first);
        runtime.register_shape_id(body_entity, body_entity, second);

        assert_eq!(runtime.body_entity(body_id), Some(body_entity));
        assert_eq!(runtime.shape_entity(first), Some(body_entity));
        assert_eq!(runtime.shape_entity(second), Some(body_entity));
        assert_eq!(runtime.body_entity_for_shape(first), Some(body_entity));
        assert_eq!(runtime.body_entity_for_shape(second), Some(body_entity));
        assert_eq!(
            runtime.body_entity_for_shape_entity(body_entity),
            Some(body_entity)
        );

        runtime.unregister_shape_id(body_entity, first);
        assert_eq!(runtime.body_entity_for_shape(first), None);
        assert_eq!(runtime.body_entity_for_shape(second), Some(body_entity));
        assert_eq!(
            runtime.body_entity_for_shape_entity(body_entity),
            Some(body_entity)
        );

        runtime.unregister_shape_id(body_entity, second);
        assert_eq!(runtime.body_entity_for_shape(second), None);
        assert_eq!(runtime.body_entity_for_shape_entity(body_entity), None);
        runtime.register_shape_id(body_entity, body_entity, second);

        runtime.unregister_body_id(body_entity, body_id);
        body_id.destroy();
        assert_eq!(runtime.body_entity(body_id), None);
        assert_eq!(runtime.shape_entity(second), None);
        assert_eq!(runtime.body_entity_for_shape(second), None);
    }
    #[test]
    fn isolated_prediction_uses_same_kcc_without_advancing_dynamic_world() {
        fn scene(prediction: bool) -> (bevy_app::App, Entity, Entity) {
            let mut app = bevy_app::App::new();
            app.insert_resource(Time::<()>::default());
            if prediction {
                let config = AhoyBox3dConfig::default();
                app.insert_resource(config)
                    .insert_non_send(Box3dRuntime::new(config));
                add_box3d_prediction_systems(&mut app, FixedUpdate);
            } else {
                app.add_plugins(AhoyBox3dPlugin::default());
            }
            app.world_mut().spawn((
                AhoyBox3dBody::STATIC,
                AhoyBox3dCollider::cuboid(Vec3::new(50.0, 0.5, 50.0)),
                Transform::from_xyz(0.0, -0.5, 0.0),
            ));
            let dynamic = app
                .world_mut()
                .spawn((
                    AhoyBox3dBody::DYNAMIC,
                    AhoyBox3dCollider::sphere(0.5),
                    Transform::from_xyz(100.0, 20.0, 0.0),
                    AhoyBox3dVelocity::linear(Vec3::new(0.0, -5.0, 0.0)),
                ))
                .id();
            let player = app
                .world_mut()
                .spawn((
                    Box3dCharacterController::default(),
                    Transform::from_xyz(0.0, 2.0, 0.0),
                ))
                .id();
            (app, player, dynamic)
        }
        let (mut authoritative, server_player, server_dynamic) = scene(false);
        let (mut predicted, client_player, client_dynamic) = scene(true);
        for _ in 0..90 {
            for (app, player) in [
                (&mut authoritative, server_player),
                (&mut predicted, client_player),
            ] {
                app.world_mut()
                    .get_mut::<AccumulatedInput>(player)
                    .unwrap()
                    .last_movement = Some(Vec2::Y);
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(Duration::from_secs_f64(1.0 / 60.0));
                app.world_mut().run_schedule(FixedUpdate);
            }
            let server = authoritative
                .world()
                .get::<Transform>(server_player)
                .unwrap();
            let client = predicted.world().get::<Transform>(client_player).unwrap();
            assert!((server.translation - client.translation).length() < 0.00001);
            assert_eq!(
                authoritative
                    .world()
                    .get::<Box3dCharacterControllerState>(server_player)
                    .unwrap()
                    .velocity,
                predicted
                    .world()
                    .get::<Box3dCharacterControllerState>(client_player)
                    .unwrap()
                    .velocity
            );
        }
        let native_y = |app: &bevy_app::App, entity| {
            app.world()
                .non_send::<Box3dRuntime>()
                .body(entity)
                .unwrap()
                .transform()
                .unwrap()
                .p
                .y
        };
        assert_eq!(native_y(&predicted, client_dynamic), 20.0);
        assert!(native_y(&authoritative, server_dynamic) < 19.0);
        assert!(
            predicted
                .world()
                .get::<Transform>(client_player)
                .unwrap()
                .translation
                .z
                .abs()
                > 1.0
        );
    }
}

fn to_box3d_vec3(value: Vec3) -> box3d::Vec3 {
    box3d::Vec3::new(value.x, value.y, value.z)
}

fn from_box3d_vec3(value: box3d::Vec3) -> Vec3 {
    Vec3::new(value.x, value.y, value.z)
}

fn to_box3d_quat(value: Quat) -> box3d::Quat {
    box3d::Quat::new(to_box3d_vec3(value.xyz()), value.w)
}

fn from_box3d_quat(value: box3d::Quat) -> Quat {
    Quat::from_xyzw(value.v.x, value.v.y, value.v.z, value.s)
}
