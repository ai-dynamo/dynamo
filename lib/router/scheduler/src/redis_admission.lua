-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- One atomic check-and-book. Rust supplies the worker preference order.
-- All ids (including u64 worker ids) stay strings. Never decode a hash as a number.
local root = KEYS[1] .. ':'
local op, id = ARGV[1], ARGV[2]
local queue, requests, owner = root..'queue', root..'requests', root..'owner'
local hashes, expiry = root..'hashes', root..'expiry'
local counts, used = root..'counts', root..'used'
local call = redis.call
local clock = call('TIME')
local now = tonumber(clock[1])*1000 + math.floor(tonumber(clock[2])/1000)
local version = call('INCR', root..'revision')
local events = {}

local function emit(kind, req, worker)
    events[#events+1] = {event=kind, request=req.request, fe=req.fe,
        priority=req.priority, blocks=req.blocks, worker=worker or nil}
end

-- Equal sequence hashes imply equal preceding blocks. Only chains with the
-- same first block can share space, so no scan of the worker's entire cache.
local function bucket(worker, chain)
    return root..'live:'..worker..':'..string.sub(chain,1,8)
end

local function shared(worker, chain)
    local best = 0
    for _,other in ipairs(call('HVALS',bucket(worker,chain))) do
        local hi = math.min(#other,#chain)/8
        local lo = 0
        while lo < hi do
            local i = math.floor((lo+hi+1)/2)
            if string.sub(chain,i*8-7,i*8) == string.sub(other,i*8-7,i*8) then
                lo = i
            else
                hi = i-1
            end
        end
        best = math.max(best,lo)
    end
    return best
end

local function release(attempt)
    local raw = call('HGET',requests,attempt)
    if not raw then return false end
    local req = cjson.decode(raw)
    local worker = call('HGET',owner,attempt)
    if worker then
        local chain = call('HGET',hashes,attempt)
        call('HDEL',bucket(worker,chain),attempt)
        local freed = req.blocks - shared(worker,chain)
        call('HINCRBY',used,worker,-freed)
        call('HINCRBY',counts,worker,-1)
        call('HDEL',owner,attempt)
        emit('release',req,worker)
    else
        call('ZREM',queue,req.ticket)
        emit('cancel',req)
    end
    call('ZREM',expiry,attempt)
    call('HDEL',requests,attempt)
    call('HDEL',hashes,attempt)
    call('SET',root..'closed:'..attempt,'1','EX',60)
    return true
end

local changed = false
for _,stale in ipairs(call('ZRANGEBYSCORE',expiry,'-inf',now,'LIMIT',0,64)) do
    changed = release(stale) or changed
end
local existing = call('HGET',requests,id)
local fresh = false
if op == 'admit' and not existing and call('EXISTS',root..'closed:'..id)==0 then
    local req = {request=ARGV[3],fe=tonumber(ARGV[4]),priority=tonumber(ARGV[5]),
        blocks=tonumber(ARGV[6]),order=cjson.decode(ARGV[8]),cap=tonumber(ARGV[9]),
        ttl=tonumber(ARGV[10]),ticket=string.format('%016d',version)..id}
    assert(req.blocks <= req.cap and #req.order>0 and #ARGV[7]%8==0 and #ARGV[7]<=8*req.blocks)
    call('HSET',requests,id,cjson.encode(req))
    call('HSET',hashes,id,ARGV[7])
    call('ZADD',expiry,now+req.ttl,id)
    call('ZADD',queue,-req.priority,req.ticket)
    emit('visible',req)
    fresh = true
    changed = true
elseif op == 'release' then
    changed = release(id) or changed
    if not existing then call('SET',root..'closed:'..id,'1','EX',60) end
elseif existing and (op=='prefill' or op=='renew') then
    local req = cjson.decode(existing)
    call('ZADD',expiry,now+req.ttl,id)
    if op=='prefill' and not req.prefilled and call('HEXISTS',owner,id)==1 then
        req.prefilled=true
        call('HSET',requests,id,cjson.encode(req))
        emit('prefill',req,call('HGET',owner,id))
    end
end

-- Score = negative strict priority. Equal scores use the monotone ticket.
-- Protect the VIP at the head while it waits for room. A release can grant
-- several requests without a network round trip between grants.
if changed or op=='check' then
    -- Bounded lookahead lets later small requests use otherwise idle slots.
    -- Do not backfill a standard request in front of a blocked VIP.
    for _,ticket in ipairs(call('ZRANGE',queue,0,15)) do
        local attempt = string.sub(ticket,17)
        local req = cjson.decode(call('HGET',requests,attempt))
        local chain = call('HGET',hashes,attempt)
        local granted = false
        for _,worker in ipairs(req.order) do
            local additional = req.blocks - shared(worker,chain)
            if tonumber(call('HGET',used,worker) or 0)+additional <= req.cap then
                call('HINCRBY',used,worker,additional)
                call('HINCRBY',counts,worker,1)
                call('HSET',bucket(worker,chain),attempt,chain)
                call('HSET',owner,attempt,worker)
                call('ZREM',queue,ticket)
                emit('book',req,worker)
                if not fresh or attempt~=id then call('PUBLISH',root..'wake',attempt..':'..worker) end
                granted=true
                break
            end
        end
        if not granted and req.priority>0 then break end
    end
end

local worker = call('HGET',owner,id)
local status = 'ok'
if op=='admit' or op=='check' then
    status = worker and 'booked' or (call('HEXISTS',requests,id)==1 and 'waiting' or 'gone')
end
if (op=='renew' or op=='prefill') and not existing then status='gone' end
local loads = {}
local rows = call('HGETALL',counts)
for i=1,#rows,2 do loads[rows[i]]=tonumber(rows[i+1]) end
return cjson.encode({revision=version,ts_us=clock[1]..string.format('%06d',tonumber(clock[2])),
   status=status,worker=worker or nil,counts=loads,pending=call('ZCARD',queue),
   events=#events>0 and events or nil})
