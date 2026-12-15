use rustc_hash::FxHashMap;
use std::borrow::Borrow;
use std::hash::Hash;

struct Node<K, V> {
    key: K,
    val: V,
    prev: Option<usize>,
    next: Option<usize>,
}

/// True O(1) insertion-ordered LRU map matching Python's `OrderedDict` + `move_to_end`/`popitem(last=False)`.
pub struct LruMap<K: Eq + Hash + Clone, V> {
    map: FxHashMap<K, usize>,
    nodes: Vec<Option<Node<K, V>>>,
    free: Vec<usize>,
    head: Option<usize>, // oldest
    tail: Option<usize>, // newest
}

impl<K: Eq + Hash + Clone, V> LruMap<K, V> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            map: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            nodes: Vec::with_capacity(cap),
            free: Vec::new(),
            head: None,
            tail: None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn contains_key<Q: ?Sized + Hash + Eq>(&self, k: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.map.contains_key(k)
    }

    #[inline]
    pub fn peek<Q: ?Sized + Hash + Eq>(&self, k: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.map
            .get(k)
            .and_then(|&idx| self.nodes[idx].as_ref().map(|n| &n.val))
    }

    #[inline]
    pub fn get_touch<Q: ?Sized + Hash + Eq>(&mut self, k: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let idx = *self.map.get(k)?;
        self.move_to_tail(idx);
        self.nodes[idx].as_ref().map(|n| &n.val)
    }

    #[inline]
    pub fn get_mut_touch<Q: ?Sized + Hash + Eq>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        let idx = *self.map.get(k)?;
        self.move_to_tail(idx);
        self.nodes[idx].as_mut().map(|n| &mut n.val)
    }

    pub fn insert_touch(&mut self, k: K, v: V) -> Option<V> {
        if let Some(&idx) = self.map.get(&k) {
            self.move_to_tail(idx);
            let old = std::mem::replace(&mut self.nodes[idx].as_mut().unwrap().val, v);
            return Some(old);
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(Node {
                key: k.clone(),
                val: v,
                prev: self.tail,
                next: None,
            });
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(Node {
                key: k.clone(),
                val: v,
                prev: self.tail,
                next: None,
            }));
            slot
        };
        if let Some(t) = self.tail {
            self.nodes[t].as_mut().unwrap().next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        self.map.insert(k, idx);
        None
    }

    pub fn remove<Q: ?Sized + Hash + Eq>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let idx = self.map.remove(k)?;
        let node = self.nodes[idx].take().unwrap();
        self.unlink_links(node.prev, node.next);
        self.free.push(idx);
        Some(node.val)
    }

    pub fn pop_oldest(&mut self) -> Option<(K, V)> {
        let idx = self.head?;
        let node = self.nodes[idx].take().unwrap();
        self.map.remove(&node.key);
        self.unlink_links(node.prev, node.next);
        self.free.push(idx);
        Some((node.key, node.val))
    }

    pub fn iter_oldest_first(&self) -> impl Iterator<Item = (&K, &V)> {
        struct Iter<'a, K, V> {
            nodes: &'a [Option<Node<K, V>>],
            cur: Option<usize>,
        }
        impl<'a, K, V> Iterator for Iter<'a, K, V> {
            type Item = (&'a K, &'a V);
            fn next(&mut self) -> Option<Self::Item> {
                let idx = self.cur?;
                let n = self.nodes[idx].as_ref()?;
                self.cur = n.next;
                Some((&n.key, &n.val))
            }
        }
        Iter {
            nodes: &self.nodes,
            cur: self.head,
        }
    }

    #[inline]
    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == Some(idx) {
            return;
        }
        let (prev, next) = {
            let n = self.nodes[idx].as_ref().unwrap();
            (n.prev, n.next)
        };
        self.unlink_links(prev, next);
        let old_tail = self.tail;
        if let Some(t) = old_tail {
            self.nodes[t].as_mut().unwrap().next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        let n = self.nodes[idx].as_mut().unwrap();
        n.prev = old_tail;
        n.next = None;
        self.tail = Some(idx);
    }

    #[inline]
    fn unlink_links(&mut self, prev: Option<usize>, next: Option<usize>) {
        if let Some(p) = prev {
            self.nodes[p].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }
        if let Some(nx) = next {
            self.nodes[nx].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
    }
}
