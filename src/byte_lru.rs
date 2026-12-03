//! A least-recently-used map of byte buffers, bounded by their total size rather than their
//! count.

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::sync::Mutex;

use bytes::Bytes;

use crate::locks::MutexExt;

pub struct ByteLru<K> {
    budget: usize,
    inner: Mutex<Inner<K>>,
}

struct Inner<K> {
    entries: HashMap<K, (Bytes, u64)>,
    /// Entries by last use, oldest first.
    order: BTreeMap<u64, K>,
    clock: u64,
    bytes: usize,
}

impl<K: Hash + Eq + Clone> ByteLru<K> {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                order: BTreeMap::new(),
                clock: 0,
                bytes: 0,
            }),
        }
    }

    pub fn get(&self, key: &K) -> Option<Bytes> {
        let mut inner = self.inner.lock_recover();
        let inner = &mut *inner;
        let (value, used) = inner.entries.get_mut(key)?;
        inner.order.remove(used);
        inner.clock += 1;
        *used = inner.clock;
        inner.order.insert(inner.clock, key.clone());
        Some(value.clone())
    }

    /// Store `value`, replacing what `key` held.
    pub fn insert(&self, key: K, value: Bytes) {
        self.insert_if(key, value, || true);
    }

    /// Store `value` only if `current` still holds once the cache is locked. A caller that
    /// changes what `current` reads before calling [`Self::remove`] can never have its removal
    /// undone by a value fetched before the change.
    pub fn insert_if(&self, key: K, value: Bytes, current: impl FnOnce() -> bool) {
        let mut inner = self.inner.lock_recover();
        if !current() {
            return;
        }
        inner.remove(&key);
        if value.len() > self.budget {
            return;
        }
        inner.clock += 1;
        let used = inner.clock;
        inner.bytes += value.len();
        inner.order.insert(used, key.clone());
        inner.entries.insert(key, (value, used));
        while inner.bytes > self.budget {
            let Some((_, oldest)) = inner.order.pop_first() else {
                break;
            };
            if let Some((evicted, _)) = inner.entries.remove(&oldest) {
                inner.bytes -= evicted.len();
            }
        }
    }

    pub fn remove(&self, key: &K) {
        self.inner.lock_recover().remove(key);
    }
}

impl<K: Hash + Eq> Inner<K> {
    fn remove(&mut self, key: &K) {
        if let Some((value, used)) = self.entries.remove(key) {
            self.order.remove(&used);
            self.bytes -= value.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(len: usize) -> Bytes {
        Bytes::from(vec![0; len])
    }

    #[test]
    fn evicts_the_least_recently_used_once_over_budget() {
        let lru = ByteLru::new(10);
        lru.insert("a", bytes(4));
        lru.insert("b", bytes(4));
        assert!(lru.get(&"a").is_some());
        lru.insert("c", bytes(4));
        assert!(lru.get(&"a").is_some());
        assert!(lru.get(&"b").is_none());
        assert!(lru.get(&"c").is_some());
    }

    #[test]
    fn replacing_an_entry_frees_what_it_held() {
        let lru = ByteLru::new(10);
        lru.insert("a", bytes(8));
        lru.insert("a", bytes(2));
        lru.insert("b", bytes(8));
        assert_eq!(lru.get(&"a").map(|v| v.len()), Some(2));
        assert!(lru.get(&"b").is_some());
    }

    #[test]
    fn a_value_larger_than_the_budget_is_not_kept() {
        let lru = ByteLru::new(10);
        lru.insert("a", bytes(4));
        lru.insert("b", bytes(11));
        assert!(lru.get(&"b").is_none());
        assert!(lru.get(&"a").is_some());
    }

    #[test]
    fn insert_if_stores_nothing_once_its_condition_fails() {
        let lru = ByteLru::new(10);
        lru.insert("a", Bytes::from_static(b"new"));
        lru.insert_if("a", Bytes::from_static(b"old"), || false);
        lru.insert_if("b", Bytes::from_static(b"old"), || false);
        assert_eq!(lru.get(&"a").as_deref(), Some(&b"new"[..]));
        assert!(lru.get(&"b").is_none());
    }
}
