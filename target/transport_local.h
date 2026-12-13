/* One fresh QID per open file. VMAs retain that file, including after close(2). */
static int local_set_hbm(struct file *file, unsigned long arg)
{
    struct mflashkv_local_hbm h;
    int ret;
    if (copy_from_user(&h, (void __user *)arg, sizeof(h))) return -EFAULT;
    mutex_lock(&target_lock);
    ret = lifecycle == READY ? set_hbm(file, &h.target) : -ENODEV;
    if (!ret) {
        struct kt_target *q = &targets[h.target.index][h.target.qid - 1];
        q->ipc = h.ipc;
        q->has_ipc = true;
    }
    mutex_unlock(&target_lock);
    return ret;
}

static unsigned long local_sqdb(struct kt_target *q)
{
    return NVME_REG_DBS + 2UL * q->ep.qid * q->ep.db_stride;
}

static int shadow_db_worker(void *arg)
{
    struct kt_target *q = arg;
    u32 *sq_shadow = (u32 *)((u8 *)q->shadow_db_page + q->ep.sqdb.addr);
    u32 *cq_shadow = (u32 *)((u8 *)q->shadow_db_page + q->ep.cqdb.addr);
    void __iomem *sq_mmio = q->bar + local_sqdb(q);
    void __iomem *cq_mmio = q->bar + local_sqdb(q) + q->ep.db_stride;
    u32 last_sq = ~0U, last_cq = ~0U;
    unsigned int idle_spins = 0;

    while (!kthread_should_stop()) {
        u32 sq = READ_ONCE(*sq_shadow);
        u32 cq = READ_ONCE(*cq_shadow);
        bool active = false;

        if (sq != last_sq) {
            dma_rmb();
            writel(sq, sq_mmio);
            last_sq = sq;
            active = true;
        }
        if (cq != last_cq) {
            dma_rmb();
            writel(cq, cq_mmio);
            last_cq = cq;
            active = true;
        }
        if (active) {
            idle_spins = 0;
        } else if (++idle_spins < 200000) {
            cpu_relax();
        } else {
            usleep_range(20, 50);
        }
    }
    return 0;
}

static int local_claim(struct file *file, struct kt_target *q, unsigned int index,
                       struct mflashkv_local_claim __user *out)
{
    int ret;
    if (file->private_data || q->state == MFLASHKV_PREPARED || q->state == MFLASHKV_CONNECTED)
        return -EBUSY;
    if (q->state != MFLASHKV_NVME_READY) return -ESTALE;
    if (hbm && (!q->hbm_owner || !q->has_ipc)) return -ENODATA;
    if (copy_to_user(&out->ipc, &q->ipc, sizeof(q->ipc))) return -EFAULT;
    ret = prepare_hbm_queue(q, index);
    if (ret) { q->state = MFLASHKV_FAULTED; return ret; }
    if (shadow_db) {
        struct page *pg = alloc_pages_node(dev_to_node(&q->ssd->dev), GFP_KERNEL | __GFP_ZERO, 0);
        if (!pg) return -ENOMEM;
        q->shadow_db_page = page_address(pg);
        q->ep.sqdb.addr = 0;
        q->ep.cqdb.addr = q->ep.db_stride;
        q->ep.sqdb.bytes = PAGE_SIZE;
        *(u32 *)((u8 *)q->shadow_db_page + q->ep.sqdb.addr) = ~0U;
        *(u32 *)((u8 *)q->shadow_db_page + q->ep.cqdb.addr) = ~0U;
        q->shadow_db_thread = kthread_run(shadow_db_worker, q, "mflashkv_db_%u_%u", index, q->ep.qid);
        if (IS_ERR(q->shadow_db_thread)) {
            ret = PTR_ERR(q->shadow_db_thread);
            q->shadow_db_thread = NULL;
            __free_page(pg);
            q->shadow_db_page = NULL;
            return ret;
        }
    } else {
        q->ep.sqdb.addr = offset_in_page(local_sqdb(q));
        q->ep.cqdb.addr = q->ep.sqdb.addr + q->ep.db_stride;
        q->ep.sqdb.bytes = PAGE_ALIGN(q->ep.cqdb.addr + sizeof(u32));
    }
    q->state = MFLASHKV_CONNECTED;
    q->local_claimed = true;
    smp_store_release(&file->private_data, q);
    return 0;
}

static int insert_dram_pages(struct vm_area_struct *vma, unsigned long addr, void *cpu, size_t bytes)
{
    struct page *page = virt_to_page(cpu);
    unsigned long end = addr + bytes;
    for (; addr < end; addr += PAGE_SIZE, ++page) {
        int ret = vm_insert_page(vma, addr, page);
        if (ret) return ret;
    }
    return 0;
}

static int local_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct kt_target *q = smp_load_acquire(&file->private_data);
    size_t bytes = vma->vm_end - vma->vm_start;
    unsigned long page = vma->vm_pgoff, addr = vma->vm_start;
    unsigned int i;
    if (!q || !(vma->vm_flags & VM_SHARED)) return -EINVAL;
    vma->vm_pgoff = 0; /* The selected resource maps from its own first page. */
    if (page == MFLASHKV_LOCAL_DB_OFFSET >> PAGE_SHIFT) {
        if (bytes != q->ep.sqdb.bytes) return -EINVAL;
        if (q->shadow_db_page)
            return insert_dram_pages(vma, addr, q->shadow_db_page, bytes);
        {
            resource_size_t base = pci_resource_start(q->ssd, 0) + (local_sqdb(q) & PAGE_MASK);
            vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
            return vm_iomap_memory(vma, base, bytes);
        }
    }
    if (hbm) return -EINVAL; /* The owner exports GPU queues and slots through IPC. */
    if (page == MFLASHKV_LOCAL_QUEUE_OFFSET >> PAGE_SHIFT) {
        if (bytes != q->queue_bytes) return -EINVAL;
        return insert_dram_pages(vma, addr, q->queues, bytes);
    }
    if (page != MFLASHKV_LOCAL_DATA_OFFSET >> PAGE_SHIFT || bytes != q->pool_bytes)
        return -EINVAL;
    for (i = 0; i < q->data_chunks; ++i) {
        size_t len = chunk_bytes(q, i);
        int ret = insert_dram_pages(vma, addr, q->data[i], len);
        if (ret) return ret;
        addr += len;
    }
    return 0;
}
