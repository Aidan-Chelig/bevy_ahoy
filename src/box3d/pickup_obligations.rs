//! Raw pickup ownership obligations, including failed retirements.
//!
//! This view borrows the private registry without validating entities, native
//! handles, runtime presence, or input authorization. Observe it after deferred
//! pickup commands have been applied and exclude mutations during the census.

use super::{Box3dPickupConstraintClaim, Box3dPickupConstraints, MAX_PICKUP_CONSTRAINTS};
use bevy_ecs::{entity::Entity, world::World};
use std::iter::FusedIterator;

/// The complete raw ownership union could not be exposed within the bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawPickupError {
    MissingRegistry,
    CapacityExceeded,
}

impl std::fmt::Display for RawPickupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingRegistry => f.write_str("missing pickup ownership registry"),
            Self::CapacityExceeded => f.write_str("pickup ownership census capacity exceeded"),
        }
    }
}

impl std::error::Error for RawPickupError {}

/// One exact registry key, without repairing mismatches or dangling entities.
#[derive(Clone, Copy, Debug)]
pub struct PickupObligation<'a> {
    /// The map/set key. Compare it independently with `claim.actor()`.
    pub actor: Entity,
    pub claim: Option<&'a Box3dPickupConstraintClaim>,
    pub blocked: bool,
}

/// Allocation-free borrowed union, ordered by raw `Entity::to_bits()`.
///
/// Ordering is deterministic for these raw keys, not a semantic cross-run order.
/// The entire union is checked before this iterator is returned. Neither a row
/// nor an empty iterator establishes native validity or collision readiness.
pub struct PickupObligations<'a> {
    registry: &'a Box3dPickupConstraints,
    keys: [Entity; MAX_PICKUP_CONSTRAINTS],
    len: usize,
    cursor: usize,
}

impl<'a> Iterator for PickupObligations<'a> {
    type Item = PickupObligation<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor == self.len {
            return None;
        }
        let actor = self.keys[self.cursor];
        self.cursor += 1;
        Some(PickupObligation {
            actor,
            claim: self.registry.records.get(&actor),
            blocked: self.registry.blocked.contains(&actor),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.cursor;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for PickupObligations<'_> {}
impl FusedIterator for PickupObligations<'_> {}

/// Borrow every record key and blocked key, including inconsistent raw rows.
///
/// The effective limit is `min(limit, 32)`. Both collection lengths and the
/// unique union length are checked before yielding any rows. A blocked row is
/// data, not an accessor error. No runtime or native read is performed.
pub fn box3d_pickup_obligations(
    world: &World,
    limit: usize,
) -> Result<PickupObligations<'_>, RawPickupError> {
    let registry = world
        .get_resource::<Box3dPickupConstraints>()
        .ok_or(RawPickupError::MissingRegistry)?;
    let limit = limit.min(MAX_PICKUP_CONSTRAINTS);
    if registry.records.len() > limit || registry.blocked.len() > limit {
        return Err(RawPickupError::CapacityExceeded);
    }

    let mut keys = [Entity::PLACEHOLDER; MAX_PICKUP_CONSTRAINTS];
    let mut len = 0;
    for actor in registry.records.keys().copied().chain(
        registry
            .blocked
            .iter()
            .copied()
            .filter(|actor| !registry.records.contains_key(actor)),
    ) {
        if len == limit {
            return Err(RawPickupError::CapacityExceeded);
        }
        keys[len] = actor;
        len += 1;
    }
    keys[..len].sort_unstable_by_key(|actor| actor.to_bits());
    Ok(PickupObligations {
        registry,
        keys,
        len,
        cursor: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box3d::{Box3dPickupConstraintError, box3d, box3d_pickup_constraint_claims};

    // Deliberately invalid native IDs: the raw view must never dereference them.
    fn claim(actor: Entity, serial: u64) -> Box3dPickupConstraintClaim {
        Box3dPickupConstraintClaim {
            actor,
            held_entity: actor,
            serial,
            joint: box3d::JointId::from_bits(0),
            submitted: box3d::DistanceJointSnapshot {
                world: box3d::WorldId::from_bits(0),
                body_a: box3d::BodyId::from_bits(0),
                body_b: box3d::BodyId::from_bits(0),
                local_frame_a: box3d::Transform::IDENTITY,
                local_frame_b: box3d::Transform::IDENTITY,
                collide_connected: false,
                constraint_hertz: 0.0,
                constraint_damping_ratio: 0.0,
                force_threshold: 0.0,
                torque_threshold: 0.0,
                length: 0.0,
                enable_spring: false,
                lower_spring_force: 0.0,
                upper_spring_force: 0.0,
                hertz: 0.0,
                damping_ratio: 0.0,
                enable_limit: false,
                min_length: 0.0,
                max_length: 0.0,
                enable_motor: false,
                max_motor_force: 0.0,
                motor_speed: 0.0,
            },
        }
    }

    fn world_with_keys(count: usize) -> (World, Vec<Entity>) {
        let mut world = World::new();
        world.init_resource::<Box3dPickupConstraints>();
        let keys = (0..count).map(|_| world.spawn_empty().id()).collect();
        (world, keys)
    }

    #[test]
    fn missing_registry_is_distinct_from_present_empty() {
        let mut world = World::new();
        assert!(matches!(
            box3d_pickup_obligations(&world, 32),
            Err(RawPickupError::MissingRegistry)
        ));
        world.init_resource::<Box3dPickupConstraints>();
        let mut rows = box3d_pickup_obligations(&world, 0).unwrap();
        assert_eq!(rows.len(), 0);
        assert_eq!(rows.size_hint(), (0, Some(0)));
        assert!(rows.next().is_none());
        assert!(rows.next().is_none());
    }

    #[test]
    fn sorted_union_preserves_borrowed_claims_and_inconsistent_rows() {
        let (mut world, keys) = world_with_keys(4);
        let dangling = keys[0];
        assert!(world.despawn(dangling));
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            // Mismatched claim actor, dangling map key, and blocked-only key.
            registry.records.insert(keys[2], claim(keys[2], 7));
            registry.records.insert(dangling, claim(keys[3], 8));
            registry.blocked.insert(keys[2]);
            registry.blocked.insert(keys[1]);
        }
        let registry = world.resource::<Box3dPickupConstraints>();
        let mut expected = vec![dangling, keys[1], keys[2]];
        expected.sort_unstable_by_key(|actor| actor.to_bits());
        let mut rows = box3d_pickup_obligations(&world, 3).unwrap();
        assert_eq!(rows.len(), 3);
        for (index, actor) in expected.into_iter().enumerate() {
            assert_eq!(rows.size_hint(), (3 - index, Some(3 - index)));
            let row = rows.next().unwrap();
            assert_eq!(row.actor, actor);
            assert_eq!(row.blocked, registry.blocked.contains(&actor));
            match (row.claim, registry.records.get(&actor)) {
                (Some(actual), Some(stored)) => assert!(std::ptr::eq(actual, stored)),
                (None, None) => assert_eq!(actor, keys[1]),
                _ => panic!("raw claim presence differs from registry"),
            }
            if actor == dangling {
                assert_eq!(row.claim.unwrap().actor(), keys[3]);
                assert!(world.get_entity(actor).is_err());
            }
        }
        assert_eq!(rows.len(), 0);
        assert!(rows.next().is_none());
        assert!(rows.next().is_none());
    }

    #[test]
    fn union_limit_is_checked_even_when_each_collection_fits() {
        let (mut world, keys) = world_with_keys(2);
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            registry.records.insert(keys[0], claim(keys[0], 1));
            registry.blocked.insert(keys[1]);
        }
        assert!(matches!(
            box3d_pickup_obligations(&world, 1),
            Err(RawPickupError::CapacityExceeded)
        ));
        assert_eq!(box3d_pickup_obligations(&world, 2).unwrap().len(), 2);
        assert!(matches!(
            box3d_pickup_obligations(&world, 0),
            Err(RawPickupError::CapacityExceeded)
        ));
    }

    #[test]
    fn exact_hard_cap_deduplicates_overlapping_keys_and_clamps_large_limit() {
        let (mut world, keys) = world_with_keys(MAX_PICKUP_CONSTRAINTS + 1);
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            for (index, &actor) in keys[..MAX_PICKUP_CONSTRAINTS].iter().enumerate() {
                registry.records.insert(actor, claim(actor, index as u64));
                registry.blocked.insert(actor);
            }
        }
        assert_eq!(box3d_pickup_obligations(&world, 32).unwrap().len(), 32);
        assert_eq!(
            box3d_pickup_obligations(&world, usize::MAX).unwrap().len(),
            32
        );
        assert!(matches!(
            box3d_pickup_obligations(&world, 31),
            Err(RawPickupError::CapacityExceeded)
        ));
        // Each collection remains within 32, but the unique union is now 33.
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            registry.blocked.remove(&keys[0]);
            registry.blocked.insert(keys[MAX_PICKUP_CONSTRAINTS]);
        }
        assert!(matches!(
            box3d_pickup_obligations(&world, usize::MAX),
            Err(RawPickupError::CapacityExceeded)
        ));
    }

    #[test]
    fn oversized_record_and_blocked_collections_are_refused_independently() {
        let (mut world, keys) = world_with_keys(MAX_PICKUP_CONSTRAINTS + 1);
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            for &actor in &keys {
                registry.records.insert(actor, claim(actor, 1));
            }
        }
        assert!(matches!(
            box3d_pickup_obligations(&world, usize::MAX),
            Err(RawPickupError::CapacityExceeded)
        ));
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            registry.records.clear();
            registry.blocked.extend(keys);
        }
        assert!(matches!(
            box3d_pickup_obligations(&world, usize::MAX),
            Err(RawPickupError::CapacityExceeded)
        ));
    }

    #[test]
    fn raw_blocked_rows_are_visible_when_validated_getter_refuses() {
        let (mut world, keys) = world_with_keys(2);
        {
            let mut registry = world.resource_mut::<Box3dPickupConstraints>();
            registry.records.insert(keys[0], claim(keys[0], 1));
            registry.blocked.insert(keys[0]);
            registry.blocked.insert(keys[1]);
        }
        assert_eq!(
            box3d_pickup_constraint_claims(&world, 32).unwrap_err(),
            Box3dPickupConstraintError::RetirementBlocked
        );
        let rows: Vec<_> = box3d_pickup_obligations(&world, 32).unwrap().collect();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|row| row.blocked));
        assert_eq!(rows.iter().filter(|row| row.claim.is_some()).count(), 1);
    }
}
